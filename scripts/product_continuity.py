"""Conservative short-term continuity IDs; never changes raw detections/IDs."""
import math
from report_real_store_video_run import overlap
SETTINGS=dict(max_gap=3,confirm_observations=3,min_score=.35,ambiguity_margin=.15,minimum_area_ratio=.35,maximum_area_ratio=2.85,minimum_iou=.1,minimum_radius=12.,radius_scale=.75,maximum_gap_radius_multiplier=2,raw_id_bonus=.05)

def center(box):return ((box[0]+box[2])/2,(box[1]+box[3])/2)
def area(box):return (box[2]-box[0])*(box[3]-box[1])

class ProductContinuity:
 def __init__(self,settings=None):self.settings=dict(SETTINGS if settings is None else settings);self.tracks={};self.next_id=1;self.last_frame=-1;self.reset_ids=set()
 def affinity(self,frame,product,track):
  c=self.settings;gap=frame-track['frame']
  if gap<1 or gap>c['max_gap']:return None
  box=product['box'];previous=track['box'];ratio=area(box)/area(previous)
  if not c['minimum_area_ratio']<=ratio<=c['maximum_area_ratio']:return None
  vx,vy=track['velocity'];predicted=[previous[0]+vx*gap,previous[1]+vy*gap,previous[2]+vx*gap,previous[3]+vy*gap];x,y=center(box);a,b=center(predicted);distance=math.hypot(x-a,y-b);radius=max(c['minimum_radius'],c['radius_scale']*math.sqrt(max(area(box),area(previous))))*min(gap,c['maximum_gap_radius_multiplier']);iou=overlap(box,predicted)
  if distance>radius or (iou<c['minimum_iou'] and distance>radius*.5):return None
  value=.65*iou+.35*max(0.,1-distance/radius)
  if product['track_id'] is not None and product['track_id']==track['raw_id']:value+=c['raw_id_bonus']
  return min(1.,value) if value>=c['min_score'] else None
 def step(self,frame,products):
  if frame<=self.last_frame:raise ValueError('Frames must increase strictly')
  self.last_frame=frame;c=self.settings;self.tracks={k:v for k,v in self.tracks.items() if frame-v['frame']<=c['max_gap']};by_detection={};by_track={};self.reset_ids=set()
  for p in products:
   box=p['box']
   if len(box)!=4 or not all(math.isfinite(v) for v in box) or box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid product box')
  for i,p in enumerate(products):
   candidates=[]
   for key,t in self.tracks.items():
    value=self.affinity(frame,p,t)
    if value is not None:candidates.append((value,key));by_track.setdefault(key,[]).append((value,i))
   by_detection[i]=sorted(candidates,reverse=True)
  for key in by_track:by_track[key].sort(reverse=True)
  accepted={};ambiguous=set()
  for i,ranked in by_detection.items():
   if not ranked:continue
   value,key=ranked[0];reverse=by_track[key];left_margin=value-(ranked[1][0] if len(ranked)>1 else 0.);right_margin=reverse[0][0]-(reverse[1][0] if len(reverse)>1 else 0.)
   if reverse[0][1]==i and left_margin>=c['ambiguity_margin'] and right_margin>=c['ambiguity_margin']:accepted[i]=(key,value)
   else:ambiguous.add(i);self.reset_ids.update(k for _,k in ranked)
  for key in self.reset_ids:
   if key in self.tracks:self.tracks[key]['hits']=0
  output=[]
  for i,p in enumerate(products):
   key=None;value=None;reason='new_spatial_track'
   if i in accepted and accepted[i][0] not in self.reset_ids:
    key,value=accepted[i];t=self.tracks[key];dt=frame-t['frame'];x,y=center(p['box']);a,b=center(t['box']);speed=max(8.,.6*math.sqrt(area(p['box'])));vx=max(-speed,min(speed,(x-a)/dt));vy=max(-speed,min(speed,(y-b)/dt));t['velocity']=[.5*t['velocity'][0]+.5*vx,.5*t['velocity'][1]+.5*vy];t['box']=list(p['box']);t['frame']=frame;t['hits']+=1
    if p['track_id'] is not None:t['raw_id']=p['track_id']
    reason='mutual_unambiguous_spatial_match'
   elif by_detection[i]:reason='ambiguous_competing_spatial_matches'
   else:
    key=self.next_id;self.next_id+=1;self.tracks[key]=dict(box=list(p['box']),frame=frame,hits=1,raw_id=p['track_id'],velocity=[0.,0.])
   hits=self.tracks[key]['hits'] if key is not None else 0;confirmed=key is not None and hits>=c['confirm_observations'];output.append(dict(product_index=i,raw_product_track_id=p['track_id'],continuity_id=key if confirmed else None,tentative_continuity_id=key,continuity_status='confirmed' if confirmed else 'tentative' if key is not None else 'uncertain',continuity_reason=reason,continuity_observations=hits,spatial_match_score=round(value,6) if value is not None else None))
  confirmed=[r['continuity_id'] for r in output if r['continuity_id'] is not None]
  if len(confirmed)!=len(set(confirmed)):raise ValueError('Continuity ID assigned twice in frame')
  return output
