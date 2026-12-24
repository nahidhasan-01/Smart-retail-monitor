"""Recover report after derived trainer cache invalidated integrity check; no retraining."""
import json,csv,html
from pathlib import Path
from collections import defaultdict
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import sha
from run_real_product_runtime_v4 import runtime_original,evaluate
from report_real_store_video_run import total_scores
from train_held_product_overlap_v2 import OUT,ROOT,WEIGHT,BASEDATA
plan=json.loads((OUT/'plan.json').read_text());mismatches=[]
for p,h in plan['input_hashes'].items():
 if sha(ROOT/p)!=h:mismatches.append(p)
assert mismatches==['data/retail/held_product_overlap_v2/labels/development.cache'],mismatches
# The copied Ultralytics cache is generated metadata, not images or annotations.
assert sha(WEIGHT)==plan['baseline_sha256'];candidate=OUT/'training/weights/last.pt';assert sha(candidate)==json.loads((OUT/'checkpoint.json').read_text())['sha256']
if (OUT/'report.json').exists():raise ValueError('Refusing report overwrite')
rows=json.loads((OUT/'revised_development_references.json').read_text());original=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text());wanted=defaultdict(set);windows=defaultdict(list);raw={}
for r in original:wanted[r['source']].add(r['frame'])
for src,frames in wanted.items():
 for r in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_10d0c16e'/Path(src).stem/'crop_proposals.csv')):
  if int(r['frame']) in frames:windows[(src,int(r['frame']))].append([int(r[k]) for k in ('x1','y1','x2','y2')])
 cap=cv2.VideoCapture(str(ROOT/src));i=0
 while i<=max(frames):
  ok,im=cap.read();assert ok
  if i in frames:raw[(src,i)]=im
  i+=1
 cap.release()
runtime=[r for r in json.loads((BASEDATA/'runtime_review.json').read_text()) if r['role']=='check'];oldpath=ROOT/'data/retail/real_held_products_development_v3'
regression=[dict(index=r['index'],project_image=str(oldpath.relative_to(ROOT))+'/'+r['image'],pixel_boxes=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]) for r in json.loads((oldpath/'regression/frames.json').read_text())]
torch.set_num_threads(4);results={}
for name,path in [('baseline',WEIGHT),('candidate',candidate)]:
 m=YOLO(str(path));overall=runtime_original(m,rows,raw,windows);multi={r['index'] for r in rows if len(r['boxes'])>1}
 results[name]=dict(revised=overall,multiple=total_scores([r for r in overall['rows'] if r['index'] in multi],'counts'),historical_original50=runtime_original(m,original,raw,windows),runtime=evaluate(m,runtime,OUT/(name+'_recovery_runtime')),regression=evaluate(m,regression,OUT/(name+'_recovery_regression')))
b,c=results['baseline'],results['candidate'];gate=all(c[k]['summary']['tp']>=b[k]['summary']['tp'] and c[k]['summary']['fp']<=b[k]['summary']['fp'] for k in ('revised','runtime','regression')) and c['multiple']['tp']>b['multiple']['tp']
report=dict(status='complete',passes_gate=gate,default_changed=False,baskets_enabled=False,independent_evaluation=False,human_verified=False,results=results,recovery='Initial report writer stopped because a copied generated Ultralytics cache was refreshed. All actual images, labels and frozen source files match. Fixed-checkpoint inference replayed without retraining or changing settings; these are consumed related development checks.',derived_cache_changed=mismatches)
(OUT/'report.json').write_text(json.dumps(report,indent=2));summary={n:{k:(v if k=='multiple' else v['summary']) for k,v in r.items()} for n,r in results.items()};print(json.dumps(summary,indent=2));print('Gate:',gate)
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Overlap correction experiment</title><style>body{font:17px system-ui;margin:30px}img{max-width:100%}</style><h1>Overlap correction experiment</h1><p>Related AI-reviewed development only; includes training fit. Basket inference disabled. Defaults unchanged.</p><p>Fixed gate passed: '+str(gate)+'</p><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre><p><a href="annotation_decisions.json">Label corrections and exclusions</a> · <a href="report.json">Full results and cache recovery record</a></p>')
