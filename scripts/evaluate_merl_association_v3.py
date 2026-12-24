"""Freeze AI relationship labels; compare dense baseline/candidate links at reviewed frames."""
import csv,json
from pathlib import Path
from collections import defaultdict
from run_real_store_videos import ROOT,sha
from associate_real_products import Associator,read_detections
from merl_overhead_association import OverheadAssociator
from report_real_store_video_run import overlap
OUT=ROOT/'outputs/merl_association_review_v3'
SOURCE=ROOT/'outputs/merl_person_association_v2'

def match(boxes,targets):
 used=set();matched={}
 for index,p in sorted(enumerate(boxes),key=lambda x:x[1]['confidence'],reverse=True):
  candidates=[(overlap(p['box'],t['box']),i) for i,t in enumerate(targets) if i not in used]
  value,j=max(candidates,default=(0.,-1))
  if value>=.5:matched[index]=j;used.add(j)
 return matched

def score_frame(label,detections,links):
 products=detections['held_product'];people=detections['person'];pm=match(products,label['products']);hm=match(people,label['people']);actor_by_track={people[i]['track_id']:label['people'][j]['actor_id'] for i,j in hm.items() if people[i]['track_id'] is not None};counts=dict(targets=len(label['products']),detected_targets=len(pm),product_misses=len(label['products'])-len(pm),correct_links=0,missing_links=0,wrong_actor_links=0,unresolved_actor_links=0,unmatched_product_links=0,negative_frame=int(not label['products']))
 for idx,link in enumerate(links):
  owner=link['linked_person_id']
  if idx not in pm:
   if owner is not None:counts['unmatched_product_links']+=1
   continue
  if owner is None:counts['missing_links']+=1
  elif owner not in actor_by_track:counts['unresolved_actor_links']+=1
  elif actor_by_track[owner]==label['products'][pm[idx]]['held_by']:counts['correct_links']+=1
  else:counts['wrong_actor_links']+=1
 return counts

def summarize(rows):
 if not rows:return {}
 total={k:sum(r['counts'][k] for r in rows) for k in rows[0]['counts']}
 total.update(reviewed_frames=len(rows),end_to_end_link_recall=total['correct_links']/total['targets'] if total['targets'] else None,detection_conditioned_link_recall=total['correct_links']/total['detected_targets'] if total['detected_targets'] else None)
 return total

def main():
 if (OUT/'evaluation.json').exists():raise ValueError('Refuse overwrite evaluation')
 labels=json.loads((ROOT/'scripts/annotations/merl_association_v3.json').read_text());infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries'];by_source=defaultdict(list)
 for r in labels['rows']:
  if sha(OUT/r['image'])!=r['image_sha256']:raise ValueError('Raw image changed')
  if r['status']=='reviewed':by_source[r['source']].append(r)
 plan=dict(annotation_sha256=sha(ROOT/'scripts/annotations/merl_association_v3.json'),input_detection_hashes={Path(s['source']).stem:sha(SOURCE/'detections'/Path(s['source']).stem/'detections.csv') for s in infos},baseline_code_sha256=sha(ROOT/'scripts/associate_real_products.py'),candidate_code_sha256=sha(ROOT/'scripts/merl_overhead_association.py'),development_subjects=['32'],check_subjects=['33','34'],matching_iou=.5,criteria='Development and check correct links must improve; wrong-actor, unresolved-actor and unmatched-product links must not increase in either partition. Product detections unchanged. Otherwise keep baseline as reference.',scope='Small AI-reviewed single-shopper sample; related camera and previously seen subjects. No independent/human-certified accuracy or multi-shopper association claim. Excluded frames are uncertain, not negatives.',candidate='Orientation-neutral person-boundary region, expanded20%, central30–70% torso excluded; unchanged temporal3-observation confirmation, two-frame maximum observation gap and margin0.15; no pose/contact/motion verification.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));allresults={};dense={}
 for name,engine_class in [('baseline',Associator),('candidate',OverheadAssociator)]:
  scored=[];dense[name]={}
  for s in infos:
   stem=Path(s['source']).stem;frames=read_detections(SOURCE/'detections'/stem/'detections.csv',s['frames_processed'],920,680);engine=engine_class();annotations={r['frame']:r for r in by_source[s['source']]};export=[]
   for frame in range(s['frames_processed']):
    links=engine.step(frame,frames[frame]['held_product'],frames[frame]['person']);export.extend(dict(frame=frame,**link) for link in links)
    if frame in annotations:
     r=annotations[frame];scored.append(dict(index=r['index'],sequence=r['sequence'],subject=r['subject'],role=r['role'],frame=frame,counts=score_frame(r,frames[frame],links)))
   dense[name][stem]=export
   if name=='baseline':
    stored=list(csv.DictReader(open(SOURCE/'associations'/stem/'associations.csv')))
    if len(stored)!=len(export) or any((a['linked_person_id'] or '')!=(str(b['linked_person_id']) if b['linked_person_id'] is not None else '') or a['status']!=b['status'] for a,b in zip(stored,export)):raise ValueError('Baseline replay mismatch')
  allresults[name]=dict(development=summarize([r for r in scored if r['role']=='development']),check=summarize([r for r in scored if r['role']=='check']),by_sequence={key:summarize([r for r in scored if r['sequence']==key]) for key in sorted({r['sequence'] for r in scored})},rows=scored)
 passed=True
 for partition in ['development','check']:
  b=allresults['baseline'][partition];c=allresults['candidate'][partition]
  passed &= c['correct_links']>b['correct_links'] and all(c[k]<=b[k] for k in ['wrong_actor_links','unresolved_actor_links','unmatched_product_links'])
 result=dict(status='complete',results=allresults,passes_development_gate=bool(passed),reviewed_frames=sum(r['status']=='reviewed' for r in labels['rows']),uncertain_frames=sum(r['status']=='uncertain' for r in labels['rows']),independent_evaluation=False,human_verified=False,default_changed=False)
 (OUT/'evaluation.json').write_text(json.dumps(result,indent=2));(OUT/'dense_links.json').write_text(json.dumps(dense))
 print(json.dumps({name:{part:v[part] for part in ['development','check']} for name,v in allresults.items()},indent=2));print('Gate:',passed,flush=True)
if __name__=='__main__':main()
