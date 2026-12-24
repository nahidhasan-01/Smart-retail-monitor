"""MERL development follow-up: retain upright support and add overhead edges."""
from associate_real_products import CONFIG,candidate_score
from merl_overhead_association import overhead_score

def hybrid_score(product,person):
 values=[v for v in [candidate_score(product,person),overhead_score(product,person)] if v is not None]
 return max(values) if values else None

class HybridAssociator:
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
    value=hybrid_score(p['box'],person['box'])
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
