"""Conservative temporal review proposals. No theft, intent or verified insertion labels."""
from collections import Counter,deque
from math import hypot,isfinite

POLICY = dict(sample_stride=3,minimum_hold_seconds=.4,minimum_hold_observations=4,
              minimum_contact_seconds=.25,minimum_contact_observations=3,
              missing_seconds=.7,withdrawal_seconds=.25,maximum_gap_seconds=.4,
              maximum_followup_seconds=2.,cooldown_seconds=8.,bag_stability_seconds=.5,
              keypoint_confidence=.55,bag_confidence=.4,product_confidence=.45,max_events=20)

def center(box):return ((box[0]+box[2])/2,(box[1]+box[3])/2)
def inside(point,box,padding=0):return box[0]-padding<=point[0]<=box[2]+padding and box[1]-padding<=point[1]<=box[3]+padding
def iou(a,b):
    overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap)
def valid_box(box):return len(box)==4 and all(isfinite(v) for v in box) and box[0]<box[2] and box[1]<box[3]

class VisibleTracks:
    """Link only observed boxes; ambiguous matches receive fresh IDs, never filled boxes."""
    def __init__(self):self.previous=[];self.next_id=1
    def step(self,time,rows):
        result=[];used=set()
        for row in rows:
            matches=sorted([(iou(row['box'],old['box']),old) for old in self.previous
                            if time-old['last_seen']<=POLICY['maximum_gap_seconds'] and old['track_id'] not in used],key=lambda pair:pair[0],reverse=True)
            unique=matches and matches[0][0]>=.2 and (len(matches)==1 or matches[0][0]-matches[1][0]>=.1)
            identifier=matches[0][1]['track_id'] if unique else self.next_id
            first=matches[0][1]['first_seen'] if unique else time
            if not unique:self.next_id+=1
            item=dict(row,track_id=identifier,first_seen=first,last_seen=time);used.add(identifier);result.append(item)
        self.previous=result
        return result

class PlacementReviewer:
    def __init__(self,width,height,fps):
        if min(width,height,fps)<=0:raise ValueError('Invalid video geometry')
        self.width=width;self.height=height;self.fps=fps;self.last_time=None
        self.products=VisibleTracks();self.bags=VisibleTracks();self.states={};self.cooldowns={}
        self.events=[];self.diagnostics=Counter();self.sampled_frames=0

    def step(self,frame,people,products,bags,baskets):
        time=frame/self.fps
        if self.last_time is not None and time<=self.last_time:raise ValueError('Event frames must strictly increase')
        if self.last_time is not None and time-self.last_time>POLICY['maximum_gap_seconds']:self.states.clear()
        self.last_time=time;self.sampled_frames+=1
        for item in [*people,*products,*bags,*baskets]:
            if not valid_box(item['box']):raise ValueError('Invalid observed box')
        products=self.products.step(time,[p for p in products if p.get('confidence',0)>=POLICY['product_confidence']])
        bags=self.bags.step(time,[b for b in bags if b.get('confidence',0)>=POLICY['bag_confidence']])
        hands=[]
        for person in people:
            box=person['box'];pid=person.get('track_id');ph=box[3]-box[1]
            if pid is None or box[0]<=2 or box[1]<=2 or box[2]>=self.width-2 or box[3]>=self.height-2:
                self.diagnostics['untracked_or_edge_person']+=1;continue
            if any(other is not person and iou(box,other['box'])>.2 for other in people):
                self.diagnostics['overlapping_people']+=1;continue
            for side,point in person.get('wrists',{}).items():
                if len(point)!=3 or point[2]<POLICY['keypoint_confidence']:continue
                hands.append(dict(key=(pid,side),person=person,point=point[:2],height=ph))
        # A product must be nearest to a single visible wrist, with a clear margin.
        assignments={};ambiguous=set()
        for product in products:
            point=center(product['box']);distances=sorted([(hypot(point[0]-h['point'][0],point[1]-h['point'][1])/h['height'],i) for i,h in enumerate(hands)])
            if not distances or distances[0][0]>.13:continue
            if len(distances)>1 and distances[1][0]-distances[0][0]<.025:
                ambiguous.update([distances[0][1],distances[1][1]]);self.diagnostics['ambiguous_hand_link']+=1;continue
            assignments.setdefault(distances[0][1],[]).append(product)
        current_keys=set();new=[]
        for index,hand in enumerate(hands):
            key=hand['key'];current_keys.add(key);point=hand['point'];ph=hand['height'];person=hand['person']
            assigned=assignments.get(index,[])
            if index in ambiguous or len(assigned)>1:
                self.states.pop(key,None);self.diagnostics['multiple_or_ambiguous_products']+=1;continue
            if any(inside(point,b['box'],ph*.02) for b in baskets):
                self.states.pop(key,None);self.diagnostics['basket_region_contact']+=1;continue
            state=self.states.setdefault(key,dict(history=deque(),contact=None,lost=None,exit=None))
            product=assigned[0] if assigned else None
            if product:
                if state.get('product_id')!=product['track_id'] or state['lost'] is not None:
                    state=dict(history=deque(),contact=None,lost=None,exit=None,product_id=product['track_id']);self.states[key]=state
                history=state['history'];history.append((time,list(product['box'])))
                while history and time-history[0][0]>3:history.popleft()
                zones=[]
                for bag in bags:
                    if time-bag['first_seen']<POLICY['bag_stability_seconds']:continue
                    if any(iou(bag['box'],basket['box'])>.25 for basket in baskets):continue
                    if inside(point,bag['box'],ph*.025) and inside(center(product['box']),bag['box'],ph*.025):
                        zones.append(('bag',bag['track_id'],bag['box']))
                if len(zones)>1:
                    state['contact']=None;self.diagnostics['ambiguous_bag']+=1;continue
                if not zones:
                    hip=person.get('hips',{}).get(key[1])
                    if hip and hip[2]>=POLICY['keypoint_confidence']:
                        zone=[hip[0]-.085*ph,hip[1]-.04*ph,hip[0]+.085*ph,hip[1]+.16*ph]
                        if inside(point,zone) and inside(center(product['box']),zone):zones=[('pocket_region',key[1],zone)]
                if not zones:state['contact']=None;continue
                kind,zid,zone=zones[0];contact=state['contact']
                if contact and (contact['kind'],contact['zone_id'])==(kind,zid):
                    contact.update(last=time,count=contact['count']+1,box=list(zone));continue
                outside=[t for t,box in history if not inside(center(box),zone,ph*.025)]
                held=len(history)>=POLICY['minimum_hold_observations'] and time-history[0][0]>=POLICY['minimum_hold_seconds']
                if held and len(outside)>=2:
                    state['contact']=dict(kind=kind,zone_id=zid,box=list(zone),first=time,last=time,count=1,hold_start=history[0][0],product_id=product['track_id'])
                continue
            contact=state['contact']
            if not contact:continue
            if any(p['track_id']==state.get('product_id') for p in products):
                self.states.pop(key,None);self.diagnostics['product_still_visible']+=1;continue
            qualified=contact['count']>=POLICY['minimum_contact_observations'] and contact['last']-contact['first']>=POLICY['minimum_contact_seconds']-1e-6
            if not qualified or (state['lost'] is None and time-contact['last']>POLICY['maximum_gap_seconds']):
                self.states.pop(key,None);continue
            if contact['kind']=='bag':
                target=next((b for b in bags if b['track_id']==contact['zone_id']),None)
                if target is None:self.states.pop(key,None);self.diagnostics['bag_not_visible']+=1;continue
                zone=target['box']
            else:
                hip=person.get('hips',{}).get(key[1])
                if not hip or hip[2]<POLICY['keypoint_confidence']:self.states.pop(key,None);continue
                zone=[hip[0]-.085*ph,hip[1]-.04*ph,hip[0]+.085*ph,hip[1]+.16*ph]
            if state['lost'] is None:state['lost']=time
            if time-state['lost']>POLICY['maximum_followup_seconds']:self.states.pop(key,None);continue
            if not inside(point,zone,ph*.05):
                if state['exit'] is None:state['exit']=time
            else:state['exit']=None
            if time-state['lost']<POLICY['missing_seconds'] or state['exit'] is None or time-state['exit']<POLICY['withdrawal_seconds']:continue
            cooldown=(key,contact['kind'],contact['zone_id'])
            if time-self.cooldowns.get(cooldown,-1000)<POLICY['cooldown_seconds']:self.states.pop(key,None);continue
            if len(self.events)>=POLICY['max_events']:self.diagnostics['event_limit']+=1;continue
            bag_event=contact['kind']=='bag'
            event=dict(id=f'event-{len(self.events)+1:04d}',kind='possible_bag_placement' if bag_event else 'uncertain_pocket_interaction',
                       status='needs_review' if bag_event else 'uncertain',audible_eligible=bag_event,person_track_id=key[0],hand=key[1],product_track_id=contact['product_id'],
                       start_frame=round(contact['hold_start']*self.fps),contact_frame=round(contact['first']*self.fps),end_frame=frame,
                       time_seconds=round(time,6),region_box=list(zone),verified_insertion=False,
                       evidence=['Product observed near one wrist over multiple samples','Visible product and wrist entered a stable bag region' if bag_event else 'Product and wrist entered an estimated hip region; pocket opening is not localized','Product subsequently unobserved while the person, wrist and target region remained visible','Wrist withdrew from the region without a linked product'],
                       limitation='Uncalibrated review proposal; occlusion and detector errors remain possible. No intent or theft inference.')
            self.events.append(event);new.append(event);self.cooldowns[cooldown]=time;self.states.pop(key,None)
        for key in list(self.states):
            if key not in current_keys:self.states.pop(key,None)
        return new

    def report(self):
        return dict(policy=POLICY,sampled_frames=self.sampled_frames,diagnostics=dict(self.diagnostics),
                    bag_candidates=sum(e['kind']=='possible_bag_placement' for e in self.events),
                    uncertain_pocket_candidates=sum(e['kind']=='uncertain_pocket_interaction' for e in self.events),
                    independent_accuracy_evaluated=False,operational_alerts_validated=False,
                    note='Zero proposals does not establish absence of placement. Bag regions are boxes, hip regions are estimates, and outcomes require visual review.')

def match_pose(people,pose_rows):
    """Attach only unambiguous, current-frame pose estimates to visible person tracks."""
    output=[];used=set()
    for person in people:
        matches=sorted([(iou(person['box'],pose['box']),i,pose) for i,pose in enumerate(pose_rows) if i not in used],key=lambda row:row[0],reverse=True)
        row=dict(person,wrists={},hips={})
        if matches and matches[0][0]>=.4 and (len(matches)==1 or matches[0][0]-matches[1][0]>.1):
            _,i,pose=matches[0];used.add(i);points=pose['keypoints']
            if len(points)==17:
                row['wrists']={'left':points[9],'right':points[10]};row['hips']={'left':points[11],'right':points[12]}
        output.append(row)
    return output
