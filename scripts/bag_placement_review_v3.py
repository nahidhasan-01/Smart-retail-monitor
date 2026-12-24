"""Experimental visible product → bag contact → loss → hand withdrawal proposals."""
from collections import Counter
from dataclasses import asdict, dataclass
from math import hypot

from placement_events_v1 import center, inside, iou


def basket_conflict(bag_box,basket_box):
    a,b,c,d=bag_box
    intersection=max(0,min(c,basket_box[2])-max(a,basket_box[0]))*max(0,min(d,basket_box[3])-max(b,basket_box[1]))
    return iou(bag_box,basket_box)>.25 or intersection/max(1.,(c-a)*(d-b))>.6


def opening_contact(product_box,opening):
    a,b,c,d=product_box
    width=max(0,min(c,opening[2])-max(a,opening[0]))
    height=max(0,min(d,opening[3])-max(b,opening[1]))
    return width/max(1.,c-a)>=.4 and width*height/max(1.,(c-a)*(d-b))>=.15


@dataclass(frozen=True)
class BagReviewPolicy:
    product_confidence: float = .45
    bag_confidence: float = .3
    keypoint_confidence: float = .55
    hold_seconds: float = .4
    hold_observations: int = 4
    contact_seconds: float = .25
    contact_observations: int = 3
    missing_seconds: float = .5
    withdrawal_seconds: float = .25
    maximum_gap_seconds: float = .4
    maximum_followup_seconds: float = 2.
    bag_stability_seconds: float = .5
    cooldown_seconds: float = 8.
    wrist_distance_person_height: float = .15
    opening_margin_person_height: float = .025
    withdrawal_margin_person_height: float = .015
    maximum_flow_detector_age: float = 1.25
    max_events: int = 20


class BagPlacementReviewer:
    def __init__(self,fps,policy=None):
        if fps<=0:raise ValueError('Positive FPS required')
        self.fps=fps;self.policy=policy or BagReviewPolicy();self.last_time=None
        self.states={};self.bag_seen={};self.cooldowns={};self.events=[];self.diagnostics=Counter()

    def supported(self,row,frame,minimum):
        if row.get('detector_confidence',0)<minimum:return False
        kind=row.get('observation_kind')
        if kind=='detector':return row.get('detector_frame')==frame
        evidence=row.get('flow_evidence') or {}
        return (kind=='optical_flow' and 0<=(frame-row.get('detector_frame',-10000))/self.fps<=self.policy.maximum_flow_detector_age
                and evidence.get('inlier_points',0)>=5 and evidence.get('inlier_fraction',0)>=.6
                and evidence.get('histogram_distance',1)<=.4 and evidence.get('median_forward_backward_error',100)<=1.5)

    def step(self,frame,people,products,bags,baskets):
        time=frame/self.fps;p=self.policy
        if self.last_time is not None and time<=self.last_time:raise ValueError('Review observations must advance')
        if self.last_time is not None and time-self.last_time>p.maximum_gap_seconds:
            self.states.clear();self.bag_seen.clear()
        self.last_time=time
        products=[row for row in products if self.supported(row,frame,p.product_confidence)]
        bags=[row for row in bags if self.supported(row,frame,p.bag_confidence)
              and not any(basket_conflict(row['box'],basket['box']) for basket in baskets)]
        current_bags={bag['id']:bag for bag in bags}
        for bag in bags:
            previous=self.bag_seen.get(bag['id'])
            first=previous['first'] if previous and time-previous['last']<=p.maximum_gap_seconds else time
            self.bag_seen[bag['id']]=dict(first=first,last=time)
        person_map={person['track_id']:person for person in people if person.get('track_id') is not None}
        observed=set();new=[]
        for product in products:
            point=center(product['box']);candidates=[]
            for pid,person in person_map.items():
                height=person['box'][3]-person['box'][1]
                if any(other_pid!=pid and iou(person['box'],other['box'])>.2 for other_pid,other in person_map.items()):continue
                distances=[(hypot(point[0]-wrist[0],point[1]-wrist[1])/height,side) for side,wrist in person.get('wrists',{}).items() if wrist[2]>=p.keypoint_confidence]
                if distances and min(distances)[0]<=p.wrist_distance_person_height:candidates.append((min(distances)[0],pid,min(distances)[1]))
            candidates.sort()
            if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<.025:
                self.diagnostics['unlinked_or_ambiguous_person']+=1;continue
            _,pid,side=candidates[0];key=product['id'];person=person_map[pid];height=person['box'][3]-person['box'][1]
            if any(inside(point,basket['box'],height*.01) for basket in baskets):
                self.states.pop(key,None);self.diagnostics['basket_product_contact']+=1;continue
            state=self.states.get(key)
            if state and (state['person_id']!=pid or time-state['last_observed']>p.maximum_gap_seconds):state=None
            if not state:
                state=dict(person_id=pid,hand=side,first=time,history=[],contact=None,last_observed=time,lost=None,withdrawal=None)
                self.states[key]=state
            observed.add(key);state['last_observed']=time;state['lost']=None;state['withdrawal']=None
            state['history'].append((time,list(point),frame,product['observation_kind']))
            state['history']=[row for row in state['history'] if time-row[0]<=3]
            zones=[]
            for bag in bags:
                seen=self.bag_seen[bag['id']]
                if time-seen['first']<p.bag_stability_seconds:continue
                a,b,c,d=bag['box'];margin=height*p.opening_margin_person_height
                opening=[a-margin,b-margin,c+margin,b+(d-b)*.45+margin]
                wrist=person.get('wrists',{}).get(state['hand'])
                near_hand=wrist and wrist[2]>=p.keypoint_confidence and hypot(wrist[0]-point[0],wrist[1]-point[1])<=height*p.wrist_distance_person_height
                # A long packet starts entering before its centre crosses the rim.
                if opening_contact(product['box'],opening) and near_hand:zones.append((bag,opening))
            if len(zones)!=1:
                if len(zones)>1:self.diagnostics['ambiguous_bag_target']+=1
                if state['contact']:state['contact']=None
                continue
            bag,opening=zones[0]
            prior=[row for row in state['history'] if not inside(row[1],opening,height*.025)]
            held=len(state['history'])>=p.hold_observations and time-state['first']>=p.hold_seconds
            if not held or len(prior)<2:continue
            contact=state['contact']
            if not contact or contact['bag_id']!=bag['id']:
                state['contact']=dict(bag_id=bag['id'],first=time,last=time,count=1,frames=[frame],outside_frames=[row[2] for row in prior],product_frames=[row[2] for row in state['history']])
            else:
                contact.update(last=time,count=contact['count']+1);contact['frames'].append(frame);contact['product_frames'].append(frame)
        for key,state in list(self.states.items()):
            if key in observed:continue
            contact=state['contact']
            if not contact or contact['count']<p.contact_observations or contact['last']-contact['first']<p.contact_seconds-1e-6:
                if time-state['last_observed']>p.maximum_gap_seconds:self.states.pop(key,None)
                continue
            bag=current_bags.get(contact['bag_id']);person=person_map.get(state['person_id'])
            if not bag or not person:
                self.states.pop(key,None);self.diagnostics['lost_bag_or_person']+=1;continue
            wrist=person.get('wrists',{}).get(state['hand']);height=person['box'][3]-person['box'][1]
            if not wrist or wrist[2]<p.keypoint_confidence:
                self.states.pop(key,None);self.diagnostics['lost_visible_wrist']+=1;continue
            # Re-identification changes cannot turn a currently visible nearby product into loss.
            if any(inside(center(other['box']),bag['box'],height*.08) for other in products):
                self.states.pop(key,None);self.diagnostics['nearby_product_still_visible']+=1;continue
            if state['lost'] is None:
                if time-contact['last']>p.maximum_gap_seconds:self.states.pop(key,None);continue
                state['lost']=time
            if time-state['lost']>p.maximum_followup_seconds:self.states.pop(key,None);continue
            a,b,c,d=bag['box'];margin=height*p.withdrawal_margin_person_height
            withdrew=wrist[1]<b-margin or wrist[0]<a-margin or wrist[0]>c+margin
            if withdrew:
                if state['withdrawal'] is None:state['withdrawal']=time
            else:state['withdrawal']=None
            if time-state['lost']<p.missing_seconds or state['withdrawal'] is None or time-state['withdrawal']<p.withdrawal_seconds:continue
            cooldown=(state['person_id'],contact['bag_id'])
            if time-self.cooldowns.get(cooldown,-1000)<p.cooldown_seconds:self.states.pop(key,None);continue
            if len(self.events)>=p.max_events:self.states.pop(key,None);continue
            event=dict(id=f'event-{len(self.events)+1:04d}',kind='possible_bag_placement',status='needs_review',audible_eligible=True,
                       person_track_id=state['person_id'],hand=state['hand'],product_track_id=key,bag_track_id=contact['bag_id'],
                       start_frame=state['history'][0][2],contact_frame=contact['frames'][0],end_frame=frame,time_seconds=round(time,6),
                       region_box=list(bag['box']),verified_insertion=False,evidence_frames=dict(outside=contact['outside_frames'],contact=contact['frames'],
                       product_observations=contact['product_frames'],last_product_frame=round(state['last_observed']*self.fps)),
                       evidence=['Detector-anchored product with image-supported continuation near one person’s visible hand',
                                 'Product moved from outside into the upper region of a separately observed personal bag',
                                 'Product became unobserved while the person, bag and wrist remained visible',
                                 'The associated wrist withdrew above or beside the bag opening'],
                       limitation='Experimental staff review cue. Occlusion, hand/object confusion and bag-box errors can cause misses or false proposals; no intent or theft judgment.')
            self.events.append(event);new.append(event);self.cooldowns[cooldown]=time;self.states.pop(key,None)
        return new

    def report(self):
        return dict(policy=asdict(self.policy),bag_candidates=len(self.events),diagnostics=dict(self.diagnostics),
                    independent_accuracy_evaluated=False,operational_alerts_validated=False)
