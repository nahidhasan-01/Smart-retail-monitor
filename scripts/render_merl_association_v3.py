"""Render a separate experimental hybrid candidate; do not replace defaults."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
SOURCE=ROOT/'outputs/merl_person_association_v2'
REVIEW=ROOT/'outputs/merl_association_review_v3'
OUT=ROOT/'outputs/merl_association_v3_candidate'

def overlay(im,frame,current,links,title):
 im=im.copy();people={p['track_id']:p for p in current['person']}
 for p,r in zip(current['held_product'],links):
  a,b,c,d=p['box'];owner=r['linked_person_id'];color=(0,220,255) if owner is not None else (40,150,255);text=f'P{owner} candidate link' if owner is not None else r['status']
  cv2.putText(im,text,(round(a),min(670,round(d)+17)),0,.43,color,1)
  if owner is not None:
   if owner not in people or r['confirmation_observations']<3:raise ValueError('Unsupported current-person link')
   x,y,z,t=people[owner]['box'];cv2.line(im,(round((a+c)/2),round((b+d)/2)),(round((x+z)/2),round((y+t)/2)),color,2)
 cv2.rectangle(im,(0,54),(920,99),(20,20,20),-1);cv2.putText(im,title,(12,73),0,.53,(0,220,255),1);cv2.putText(im,'DEVELOPMENT | geometric support, not verified contact/ownership/actions',(12,93),0,.46,(0,220,255),1)
 return im

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite candidate output')
 follow=json.loads((REVIEW/'followup/evaluation.json').read_text())
 if not follow['passes_relationship_development_gate']:raise ValueError('Relationship development gate failed')
 OUT.mkdir();(OUT/'clips').mkdir();infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries'];dense=json.loads((REVIEW/'followup/dense_links.json').read_text());labels=json.loads((ROOT/'scripts/annotations/merl_association_v3.json').read_text())['rows'];plan=dict(scope='Post-diagnosis hybrid development candidate; original strict-IoU gate failed. Relationship-specific analysis passed on provisional single-shopper labels. Not an independent benchmark or default promotion.',input_hashes={Path(s['source']).stem:sha(SOURCE/'detections'/Path(s['source']).stem/'detections.csv') for s in infos},label_sha256=sha(ROOT/'scripts/annotations/merl_association_v3.json'),link_sha256=sha(REVIEW/'followup/dense_links.json'),candidate_code_sha256=sha(ROOT/'scripts/merl_association_hybrid.py'),default_changed=False)
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));results=[];clips=[]
 for s in infos:
  stem=Path(s['source']).stem;folder=OUT/stem;folder.mkdir();count=s['frames_processed'];frames=read_detections(SOURCE/'detections'/stem/'detections.csv',count,920,680);mapped={name:defaultdict(list) for name in ['baseline','hybrid']}
  for name in mapped:
   for row in dense[name][stem]:mapped[name][row['frame']].append(row)
  centers={r['sequence']:int(r['sequence'].split('_')[1]) for r in labels if Path(r['source']).stem==stem};writers={};clipcounts=Counter()
  for key,center in centers.items():
   path=OUT/'clips'/f'{key}.mp4';w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(1840,680))
   if not w.isOpened():raise ValueError('Cannot open clip writer')
   writers[key]=w
  cap=cv2.VideoCapture(str(SOURCE/'detections'/stem/'annotated.mp4'));writer=cv2.VideoWriter(str(folder/'associated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(920,680));n=0;counts=Counter();export=[]
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open full video')
  try:
   while True:
    ok,im=cap.read()
    if not ok:break
    links=mapped['hybrid'][n];current=frames[n]
    if len(links)!=len(current['held_product']):raise ValueError('Product row coverage mismatch')
    picture=overlay(im,n,current,links,'HYBRID OVERHEAD ASSOCIATION CANDIDATE');writer.write(picture)
    for r,p in zip(links,current['held_product']):
     counts[r['status']]+=1;export.append(dict(**r,detection_row=p['detection_row'],time_seconds_approx=n/s['fps']))
    for key,center in centers.items():
     if center-20<=n<=center+20:
      old=overlay(im,n,current,mapped['baseline'][n],'BASELINE ASSOCIATION');writers[key].write(cv2.hconcat([old,picture]));clipcounts[key]+=1
    if f'frame_{n:06}.jpg' in s['samples']:cv2.imwrite(str(folder/f'frame_{n:06}.jpg'),picture)
    n+=1
  finally:
   cap.release();writer.release()
   for w in writers.values():w.release()
  if n!=count:raise ValueError('Incomplete input video')
  with (folder/'associations.csv').open('w',newline='') as f:
   fields=['frame','product_index','product_track_id','candidate_person_id','linked_person_id','status','reason','geometric_score','score_margin','confirmation_observations','detection_row','time_seconds_approx'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(export)
  cap=cv2.VideoCapture(str(folder/'associated.mp4'));verified=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape[:2]!=(680,920):raise ValueError('Bad dimensions')
   verified+=1
  cap.release()
  if verified!=count or len(export)!=s['detections_by_class']['held_product']:raise ValueError('Frame/product coverage changed')
  for key,center in centers.items():
   cap=cv2.VideoCapture(str(OUT/'clips'/f'{key}.mp4'));seen=0
   while True:
    ok,im=cap.read()
    if not ok:break
    if im.shape[:2]!=(680,1840):raise ValueError('Bad comparison clip dimensions')
    seen+=1
   cap.release()
   if seen!=41 or seen!=clipcounts[key]:raise ValueError('Comparison clip incomplete')
   clips.append(dict(sequence=key,frames=seen,source_start=center-20,source_end_inclusive=center+20))
  result=dict(video=stem,frames=count,verified_frames=verified,product_observations=len(export),status_counts=dict(counts));results.append(result);print(json.dumps(result),flush=True)
 report=dict(status='complete',videos=results,clips=clips,verified_full_frames=sum(r['verified_frames'] for r in results),product_observations=sum(r['product_observations'] for r in results),default_changed=False,independent_evaluation=False,human_verified=False,association_accuracy=None)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));cards=''.join(f'<section><h2>{r["video"]}</h2><a href="{r["video"]}/associated.mp4">Full hybrid candidate video</a> · <a href="../merl_person_association_v2/associations/{r["video"]}/associated.mp4">Baseline video</a> · <a href="{r["video"]}/associations.csv">Every association</a></section>' for r in results)
 clipcards=''.join(f'<article><h3>{r["sequence"]}</h3><p>Left baseline; right candidate. Only three sampled frames per window have provisional relationship labels.</p><video controls preload="none" src="clips/{r["sequence"]}.mp4" width="1000"></video></article>' for r in clips)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL association candidate review</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}a{color:#9ce}video{max-width:100%}section,article{margin:24px 0}</style><h1>Experimental overhead association candidate</h1><p>Original strict-IoU candidate failed; preserved. Hybrid follow-up and relationship matcher were introduced after diagnosis. This is provisional single-shopper development work, not independent accuracy or verified ownership. Detections and defaults are unchanged.</p><p><a href="../merl_association_review_v3/index.html">All relationship labels, uncertainties and evaluation policies</a> · <a href="../merl_association_review_v3/followup/index.html">Follow-up annotated comparison</a></p>'+cards+'<h2>Short sequence comparisons</h2>'+clipcards)
 print('Complete',OUT,flush=True)
if __name__=='__main__':main()
