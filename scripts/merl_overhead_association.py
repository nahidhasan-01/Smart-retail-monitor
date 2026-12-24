"""Camera-specific association candidate: orientation-neutral boundary proximity."""
import math
from associate_real_products import CONFIG

def overhead_score(product,person):
 x,y,z,t=product;a,b,c,d=person;w=c-a;h=d-b
 if min(w,h)<=0:return None
 rx=((x+z)/2-a)/w;ry=((y+t)/2-b)/h
 if not -.20<=rx<=1.20 or not -.20<=ry<=1.20:return None
 # A central torso detection is weak evidence of hand contact. All four
 # boundaries are eligible in an overhead view, unlike an upright body proxy.
 if .30<rx<.70 and .30<ry<.70:return None
 distance=min(abs(rx),abs(rx-1),abs(ry),abs(ry-1))
 return max(0.,1-distance/.5)

class OverheadAssociator:
 def __init__(self):self.config=dict(CONFIG);self.state={};self.last_frame=-1
 def step(self,frame,products,people):
  if frame<=self.last_frame:raise ValueError('Frames must increase strictly')
  self.last_frame=frame;c=self.config;self.state={k:v for k,v in self.state.items() if frame-v['frame']<=c['expiry_frames']};output=[]
  ids=[p['track_id'] for p in products if p['track_id'] is not None]
  if len(ids)!=len(set(ids)):raise ValueError('Duplicate product track in same frame')
  for idx,p in enumerate(products):
   ranked=[]
   for person in people:
    if person['track_id'] is None:continue
    value=overhead_score(p['box'],person['box'])
    if value is not None:ranked.append((value,person['track_id']))
   ranked.sort(reverse=True);best=ranked[0] if ranked else (0.,None);margin=best[0]-(ranked[1][0] if len(ranked)>1 else 0.);candidate=None;streak=0;status='unassigned';reason='no_current_person_boundary_support';pid=p['track_id']
   if best[1] is not None and best[0]>=c['min_score']:
    if margin<c['min_margin']:status='uncertain';reason='multiple_similar_person_candidates'
    elif pid is None:status='uncertain';reason='product_track_unconfirmed'
    else:
     candidate=best[1];old=self.state.get(pid);streak=old['streak']+1 if old and old['person']==candidate and frame-old['frame']<=c['max_observation_gap'] else 1;status='linked' if streak>=c['confirmation_observations'] else 'tentative';reason='overhead_boundary_temporal_candidate' if status=='linked' else 'awaiting_temporal_confirmation'
   elif best[1] is not None:reason='weak_geometric_support'
   if pid is not None:
    if candidate is None:self.state.pop(pid,None)
    else:self.state[pid]=dict(person=candidate,frame=frame,streak=streak)
   output.append(dict(product_index=idx,product_track_id=pid,candidate_person_id=candidate,linked_person_id=candidate if status=='linked' else None,status=status,reason=reason,geometric_score=round(best[0],6),score_margin=round(margin,6),confirmation_observations=streak))
  return output
