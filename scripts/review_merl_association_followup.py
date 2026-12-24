"""Post-diagnosis association analysis, preserving original strict-IoU results."""
import json,csv
from pathlib import Path
from collections import defaultdict
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import Associator,read_detections
from merl_association_hybrid import HybridAssociator
from evaluate_merl_association_v3 import match,score_frame,summarize
OUT=ROOT/'outputs/merl_association_review_v3'
FOLLOW=OUT/'followup'
SOURCE=ROOT/'outputs/merl_person_association_v2'

def relationship_match(predictions,targets):
 matched=match(predictions,targets);used=set(matched.values())
 for i,p in sorted(enumerate(predictions),key=lambda x:x[1]['confidence'],reverse=True):
  if i in matched:continue
  a,b,c,d=p['box'];cx=(a+c)/2;cy=(b+d)/2;area=(c-a)*(d-b);eligible=[]
  for j,t in enumerate(targets):
   if j in used:continue
   x,y,z,u=t['box'];coverage=max(0,min(c,z)-max(a,x))*max(0,min(d,u)-max(b,y))/area
   if x<=cx<=z and y<=cy<=u and coverage>=.6:eligible.append(j)
  # A partial prediction must identify exactly one remaining visible product.
  if len(eligible)==1:matched[i]=eligible[0];used.add(eligible[0])
 return matched

def relationship_counts(label,detections,links):
 pm=relationship_match(detections['held_product'],label['products']);hm=match(detections['person'],label['people']);actors={detections['person'][i]['track_id']:label['people'][j]['actor_id'] for i,j in hm.items() if detections['person'][i]['track_id'] is not None};counts=dict(targets=len(label['products']),detected_targets=len(pm),product_misses=len(label['products'])-len(pm),correct_links=0,missing_links=0,wrong_actor_links=0,unresolved_actor_links=0,unmatched_product_links=0,negative_frame=int(not label['products']))
 for idx,r in enumerate(links):
  owner=r['linked_person_id']
  if idx not in pm:
   if owner is not None:counts['unmatched_product_links']+=1
  elif owner is None:counts['missing_links']+=1
  elif owner not in actors:counts['unresolved_actor_links']+=1
  elif actors[owner]==label['products'][pm[idx]]['held_by']:counts['correct_links']+=1
  else:counts['wrong_actor_links']+=1
 return counts

def main():
 if FOLLOW.exists():raise ValueError('Refusing to overwrite follow-up')
 FOLLOW.mkdir();labels=json.loads((ROOT/'scripts/annotations/merl_association_v3.json').read_text());annotations=defaultdict(dict)
 for r in labels['rows']:
  if r['status']=='reviewed':annotations[r['source']][r['frame']]=r
 original=json.loads((OUT/'plan.json').read_text());infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries']
 if sha(ROOT/'scripts/annotations/merl_association_v3.json')!=original['annotation_sha256']:raise ValueError('Labels changed after first evaluation')
 plan=dict(parent_strict_evaluation_sha256=sha(OUT/'evaluation.json'),annotation_sha256=original['annotation_sha256'],candidate_sha256=sha(ROOT/'scripts/merl_association_hybrid.py'),matcher='For association only: strict IoU0.5 match first; then unique unmatched GT product containing prediction center with >=60% prediction-area coverage. One-to-one; no ambiguous fallback. Strict IoU results retained separately.',reason='First candidate lost valid upright links and strict IoU classified correct-owner partial aisle-crop boxes as unmatched. Revised candidate retains original geometric support. Relationship matcher introduced after diagnosis; this is not confirmatory evaluation.',criteria='Development and check correct relationship links must improve; wrong, unresolved and unmatched-product links must not increase; original strict counts still reported.',scope='Post-diagnosis AI-labeled single-shopper development analysis, not independent validation. No defaults or detections changed.')
 (FOLLOW/'plan.json').write_text(json.dumps(plan,indent=2));results={};dense={};retained={}
 for name,cls in [('baseline',Associator),('hybrid',HybridAssociator)]:
  scored=[];strict=[];dense[name]={};retained[name]={}
  for s in infos:
   stem=Path(s['source']).stem;frames=read_detections(SOURCE/'detections'/stem/'detections.csv',s['frames_processed'],920,680);engine=cls();export=[];retained[name][stem]={}
   if sha(SOURCE/'detections'/stem/'detections.csv')!=original['input_detection_hashes'][stem]:raise ValueError('Input detections changed')
   for frame in range(s['frames_processed']):
    links=engine.step(frame,frames[frame]['held_product'],frames[frame]['person']);export.extend(dict(frame=frame,**x) for x in links)
    if frame in annotations[s['source']]:
     r=annotations[s['source']][frame];info=dict(index=r['index'],sequence=r['sequence'],subject=r['subject'],role=r['role'],frame=frame);scored.append(dict(**info,counts=relationship_counts(r,frames[frame],links)));strict.append(dict(**info,counts=score_frame(r,frames[frame],links)));retained[name][stem][frame]=links
   dense[name][stem]=export
  results[name]=dict(relationship={part:summarize([r for r in scored if r['role']==part]) for part in ['development','check']},strict_iou={part:summarize([r for r in strict if r['role']==part]) for part in ['development','check']},rows=scored,strict_rows=strict)
 passed=True
 for part in ['development','check']:
  b=results['baseline']['relationship'][part];c=results['hybrid']['relationship'][part];passed &= c['correct_links']>b['correct_links'] and all(c[k]<=b[k] for k in ['wrong_actor_links','unresolved_actor_links','unmatched_product_links'])
 report=dict(status='complete',results=results,passes_relationship_development_gate=bool(passed),independent_evaluation=False,human_verified=False,original_strict_gate_passed=False,default_changed=False)
 (FOLLOW/'evaluation.json').write_text(json.dumps(report,indent=2));(FOLLOW/'dense_links.json').write_text(json.dumps(dense));cards=[]
 for r in labels['rows']:
  if r['status']!='reviewed':continue
  stem=Path(r['source']).stem;frame=r['frame'];s=next(s for s in infos if Path(s['source']).stem==stem);frames=read_detections(SOURCE/'detections'/stem/'detections.csv',s['frames_processed'],920,680)
  for name in ['baseline','hybrid']:
   im=cv2.imread(str(OUT/r['image']))
   for actor in r['people']:
    a,b,c,d=actor['box'];cv2.rectangle(im,(a,b),(c,d),(0,220,255),1)
   for p in r['products']:
    a,b,c,d=p['box'];cv2.rectangle(im,(a,b),(c,d),(255,0,255),2)
   people={p['track_id']:p for p in frames[frame]['person']}
   for p,link in zip(frames[frame]['held_product'],retained[name][stem][frame]):
    a,b,c,d=p['box'];cv2.rectangle(im,(round(a),round(b)),(round(c),round(d)),(255,170,40),1);owner=link['linked_person_id']
    if owner is not None:
     x,y,z,u=people[owner]['box'];cv2.line(im,(round((a+c)/2),round((b+d)/2)),(round((x+z)/2),round((y+u)/2)),(0,220,255),2)
   cv2.imwrite(str(FOLLOW/f'{name}_{r["index"]:02}.jpg'),im)
  cards.append(f'<article><h2>{r["sequence"]}, frame {frame}</h2><p>Baseline left; hybrid right. Yellow: AI actor box/link. Magenta: AI held-product boxes. Blue: fixed product detections.</p><img src="baseline_{r["index"]:02}.jpg"><img src="hybrid_{r["index"]:02}.jpg"></article>')
 summary={k:dict(relationship=v['relationship'],strict_iou=v['strict_iou']) for k,v in results.items()}
 (FOLLOW/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Association relationship follow-up</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}a{color:#9ce}img{max-width:48%}</style><h1>Post-diagnosis relationship development check</h1><p>Matcher and hybrid variant introduced after inspecting the failed original experiment. Original strict results preserved. AI-reviewed single-shopper sample; not independent accuracy.</p><pre>'+json.dumps(summary,indent=2)+'</pre>'+''.join(cards))
 print(json.dumps(summary,indent=2));print('Relationship gate:',passed)
if __name__=='__main__':main()
