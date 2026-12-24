"""Verify and render frozen overlap experiment; does not select new settings."""
import json,csv,html,shutil
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_real_store_videos import merge,sha
from report_real_store_video_run import score,total_scores
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/experiments/held_product_overlap_v2';DATA=ROOT/'data/retail/held_product_overlap_v2'
def main():
 report=json.loads((OUT/'report.json').read_text());plan=json.loads((OUT/'plan.json').read_text());refs=json.loads((OUT/'revised_development_references.json').read_text());training=json.loads((DATA/'frames.json').read_text())
 for p,h in plan['input_hashes'].items():
  if p.endswith('.cache'):
   assert p in report['derived_cache_changed'];continue
  assert sha(ROOT/p)==h,p
 base=ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt';candidate=OUT/'training/weights/last.pt';assert sha(base)==plan['baseline_sha256'];assert sha(candidate)==json.loads((OUT/'checkpoint.json').read_text())['sha256']
 epochs=list(csv.DictReader(open(OUT/'training/results.csv')));assert len(epochs)==20 and int(epochs[-1]['epoch'])==20
 assert len(training)==83
 for r in training:
  im=cv2.imread(str(DATA/r['image']));assert im.shape[:2]==(480,480)
  label=DATA/Path(r['image'].replace('images/','labels/')).with_suffix('.txt');lines=[x.split() for x in label.read_text().splitlines()];assert len(lines)==len(r['boxes'])
  for line,box in zip(lines,r['boxes']):
   assert line[0]=='0' and all(abs(float(a)-b)<1e-8 for a,b in zip(line[1:],box))
   x,y,w,h=box;assert 0<=x-w/2<x+w/2<=1 and 0<=y-h/2<y+h/2<=1
 logs=Path('/tmp/held_overlap_v2_tests.log').read_text();assert 'Ran 151 tests' in logs and '\nOK' in logs;shutil.copy('/tmp/held_overlap_v2_tests.log',OUT/'tests.log');shutil.copy('/tmp/held_overlap_v2_training.log',OUT/'training.log')
 wanted=defaultdict(dict);windows=defaultdict(list);raw={}
 for r in refs:wanted[r['source']][r['frame']]=r
 for src,frames in wanted.items():
  for r in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_10d0c16e'/Path(src).stem/'crop_proposals.csv')):
   if int(r['frame']) in frames:windows[(src,int(r['frame']))].append([int(r[k]) for k in ('x1','y1','x2','y2')])
  cap=cv2.VideoCapture(str(ROOT/src));i=0
  while i<=max(frames):
   ok,im=cap.read();assert ok
   if i in frames:raw[(src,i)]=im
   i+=1
  cap.release()
 torch.set_num_threads(4);models=[YOLO(str(base)),YOLO(str(candidate))];cards=[]
 for r in refs:
  frame=raw[(r['source'],r['frame'])];bounds=windows[(r['source'],r['frame'])];a,b,c,d=r['crop_xyxy'];gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']];panels=[]
  for name,model in zip(('baseline','candidate'),models):
   proposals=[]
   if bounds:
    for (x,y,z,t),p in zip(bounds,model.predict([frame[y:t,x:z] for x,y,z,t in bounds],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)):
     v=p.boxes.data.cpu().numpy().copy();v[:,[0,2]]+=x;v[:,[1,3]]+=y;proposals.extend(v.tolist())
   pred=[([max(0,float(x-a)),max(0,float(y-b)),min(480,float(z-a)),min(480,float(t-b))],float(conf)) for x,y,z,t,conf,_ in merge(proposals) if a<=(x+z)/2<c and b<=(y+t)/2<d]
   expected=next(x['counts'] for x in report['results'][name]['revised']['rows'] if x['index']==r['index']);assert score(gt,pred)==expected
   image=frame[b:d,a:c].copy()
   for x,y,z,t in gt:cv2.rectangle(image,(round(x),round(y)),(round(z),round(t)),(0,220,255),2)
   for (x,y,z,t),conf in pred:cv2.rectangle(image,(round(x),round(y)),(round(z),round(t)),(60,255,80),2)
   cv2.putText(image,name,(10,25),0,.7,(255,255,255),2);panels.append(image)
  cv2.imwrite(str(OUT/f'compare_{r["index"]:03}.jpg'),np.hstack(panels));cards.append(f'<article><h3>Moment {r["index"]}, {Path(r["source"]).name}, frame {r["frame"]}</h3><img loading="lazy" style="max-width:100%" src="compare_{r["index"]:03}.jpg"></article>')
 b=report['results']['baseline'];c=report['results']['candidate'];gate=all(c[k]['summary']['tp']>=b[k]['summary']['tp'] and c[k]['summary']['fp']<=b[k]['summary']['fp'] for k in ('revised','runtime','regression')) and c['multiple']['tp']>b['multiple']['tp'];assert gate==report['passes_gate']
 verification=dict(status='passed',tests_passed=151,training_images_verified=len(training),epochs_verified=20,model_classes_verified=all(m.names=={0:'held_product'} for m in models),frozen_hashes_verified=True,revised_comparison_frames_replayed=len(refs),gate_replayed=True)
 (OUT/'verification.json').write_text(json.dumps(verification,indent=2))
 decision=dict(status='complete',passes_gate=gate,default_changed=False,baseline_retained=True,baskets_deferred=True,human_verified=False,independent_accuracy_established=False,reason='Candidate remains separately versioned; baseline preserved. '+('Development gate passed, but these related checks do not establish independent accuracy.' if gate else 'Fixed improvement gate failed; do not promote candidate.'))
 (OUT/'decision.json').write_text(json.dumps(decision,indent=2));p=OUT/'index.html';s=p.read_text().replace('../../../held_product_overlap_v2_review/','../../held_product_overlap_v2_review/');s=s.replace('<h1>Overlap correction experiment</h1>','<h1>Overlap correction experiment</h1><p><strong>'+html.escape(decision['reason'])+'</strong></p><p>151 tests passed; 83 training images, 20 epochs, frozen hashes and all 48 revised comparison moments verified. <a href="verification.json">Verification</a> · <a href="decision.json">Decision</a></p>');p.write_text(s+'<h2>Same raw frames, fixed runtime windows</h2><p>V4 baseline left, candidate right. Yellow: revised provisional references; green: predictions. Includes training moments.</p>'+''.join(cards))
 print(json.dumps(dict(decision=decision,verification=verification),indent=2))
if __name__=='__main__':main()
