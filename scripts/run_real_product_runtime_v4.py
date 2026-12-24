"""Fixed runtime-context correction experiment; all checks are development only."""
import csv,json,shutil,time
from pathlib import Path
from collections import defaultdict
import cv2,torch,yaml
from ultralytics import YOLO
from finalize_real_product_ai_review import sha
from report_real_store_video_run import score,total_scores
from run_real_store_videos import merge
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/real_product_runtime_v4'
DATA=ROOT/'data/retail/real_held_products_development_v4'
PANEL=ROOT/'outputs/real_product_runtime_v4'
BASE=ROOT/'outputs/experiments/real_held_products_45d48dfc/training/weights/last.pt'

def evaluate(model,rows,folder):
 folder.mkdir(parents=True);scores=[]
 for r in rows:
  im=cv2.imread(str(ROOT/r['project_image']));p=model.predict(im,conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)[0]
  preds=[(v[:4],v[4]) for v in p.boxes.data.tolist()]
  gt=r['pixel_boxes'];scores.append(dict(index=r['index'],counts=score(gt,preds),predictions=preds))
  overlay=p.plot()
  for a,b,c,d in gt:cv2.rectangle(overlay,(round(a),round(b)),(round(c),round(d)),(0,220,255),2)
  cv2.imwrite(str(folder/f"{r['index']}.jpg"),overlay)
 return dict(summary=total_scores(scores,'counts'),rows=scores)

def runtime_original(model,labels,raw,windows):
 scores=[]
 for r in labels:
  key=(r['source'],r['frame']);im=raw[key];data=[];bounds=windows[key]
  if bounds:
   predictions=model.predict([im[b:d,a:c] for a,b,c,d in bounds],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
   for (a,b,c,d),p in zip(bounds,predictions):
    v=p.boxes.data.cpu().numpy().copy();v[:,[0,2]]+=a;v[:,[1,3]]+=b;data.extend(v.tolist())
  a,b,c,d=r['crop_xyxy'];local=[]
  for x,y,z,t,conf,_ in merge(data):
   if a<=(x+z)/2<c and b<=(y+t)/2<d:local.append(([max(0,float(x-a)),max(0,float(y-b)),min(480,float(z-a)),min(480,float(t-b))],float(conf)))
  gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
  scores.append(dict(index=r['index'],counts=score(gt,local)))
 return dict(summary=total_scores(scores,'counts'),rows=scores)

def main():
 if OUT.exists() or DATA.exists():raise ValueError('Refusing to overwrite experiment/data')
 torch.set_num_threads(4);OUT.mkdir(parents=True)
 annotations=json.loads((ROOT/'scripts/annotations/real_product_runtime_v4.json').read_text())
 candidates=json.loads((PANEL/'candidates.json').read_text());retained=[]
 source=ROOT/'data/retail/real_held_products_development_v3'
 shutil.copytree(source/'images',DATA/'images');shutil.copytree(source/'labels',DATA/'labels')
 training=json.loads((source/'frames.json').read_text());checks=[]
 for r in candidates:
  a=annotations['rows'][r['index']]
  if a['excluded']:continue
  rec=dict(**r,pixel_boxes=a['boxes'],note=a['note'],ai_reviewed=True,human_verified=False,image_sha256=sha(PANEL/r['image']),group='unconfirmed_recording_session')
  rec['project_image']=str((PANEL/r['image']).relative_to(ROOT));retained.append(rec)
  if r['role']=='check':checks.append(rec);continue
  name=f"runtime_{r['index']:02}.jpg";shutil.copy2(PANEL/r['image'],DATA/'images/development'/name)
  boxes=[[(x+z)/960,(y+t)/960,(z-x)/480,(t-y)/480] for x,y,z,t in a['boxes']]
  (DATA/'labels/development'/Path(name).with_suffix('.txt')).write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in b)+'\n' for b in boxes))
  training.append(dict(rec,image='images/development/'+name,boxes=boxes))
 oldchecks=json.loads((source/'regression/frames.json').read_text())
 train_keys={(r['source'],r['frame']) for r in training};check_keys={(r['source'],r['frame']) for r in checks+oldchecks}
 if train_keys&check_keys:raise ValueError('Exact check frames entered training')
 (DATA/'frames.json').write_text(json.dumps(training,indent=2));(DATA/'runtime_review.json').write_text(json.dumps(retained,indent=2))
 files={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()}
 plan=dict(epochs=20,checkpoint='last.pt',warm_start=str(BASE.relative_to(ROOT)),baseline_sha256=sha(BASE),confidence=.25,nms_iou=.5,match_iou=.5,search='unchanged baseline 640 person input, zero memory; stored exact windows',criteria='Original50 full pipeline TP >=59, FP <=5; runtime panel TP must not decrease and FP must decrease; previous regression TP must not decrease and FP must not increase. All required.',scope='Related-footage AI-reviewed development checks only; no independent evaluation or human verification.',input_hashes=files)
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
 labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text());wanted=defaultdict(dict);windows=defaultdict(list);raw={}
 for r in labels:wanted[r['source']][r['frame']]=r
 for src,frames in wanted.items():
  for row in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_f6dc8e98'/Path(src).stem/'crop_proposals.csv')):
   f=int(row['frame'])
   if f in frames:windows[(src,f)].append([int(row[k]) for k in ['x1','y1','x2','y2']])
  cap=cv2.VideoCapture(str(ROOT/src));i=0
  while i<=max(frames):
   ok,im=cap.read()
   if not ok:break
   if i in frames:raw[(src,i)]=im
   i+=1
  cap.release()
 regression=[dict(index=r['index'],project_image=str(source.relative_to(ROOT))+'/'+r['image'],pixel_boxes=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]) for r in oldchecks]
 results={};model=YOLO(str(BASE))
 results['baseline']=dict(original50=runtime_original(model,labels,raw,windows),runtime=evaluate(model,checks,OUT/'baseline_runtime'),regression=evaluate(model,regression,OUT/'baseline_regression'))
 print('Baseline', {k:v['summary'] for k,v in results['baseline'].items()},flush=True)
 config=OUT/'fit_only.yaml';config.write_text(yaml.safe_dump(dict(path=str(DATA),train='images/development',val='images/development',names={0:'held_product'})))
 model.train(data=str(config),epochs=20,patience=0,device='cpu',imgsz=480,batch=4,workers=0,seed=42,deterministic=True,optimizer='AdamW',lr0=.0005,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 weight=OUT/'training/weights/last.pt';model=YOLO(str(weight))
 results['candidate']=dict(original50=runtime_original(model,labels,raw,windows),runtime=evaluate(model,checks,OUT/'candidate_runtime'),regression=evaluate(model,regression,OUT/'candidate_regression'))
 b=results['baseline'];c=results['candidate'];passed=(c['original50']['summary']['tp']>=b['original50']['summary']['tp'] and c['original50']['summary']['fp']<=b['original50']['summary']['fp'] and c['runtime']['summary']['tp']>=b['runtime']['summary']['tp'] and c['runtime']['summary']['fp']<b['runtime']['summary']['fp'] and c['regression']['summary']['tp']>=b['regression']['summary']['tp'] and c['regression']['summary']['fp']<=b['regression']['summary']['fp'])
 for p,digest in files.items():
  if sha(ROOT/p)!=digest:raise ValueError('Frozen dataset changed')
 if sha(BASE)!=plan['baseline_sha256']:raise ValueError('Baseline changed')
 report=dict(status='complete',training_images=len(training),added_runtime_crops=len(training)-76,check_crops=len(checks),results=results,passes_criteria=passed,default_changed=False,independent_evaluation=False,human_verified=False,candidate=str(weight.relative_to(ROOT)),candidate_sha256=sha(weight))
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{n:v['summary'] for n,v in x.items()} for k,x in results.items()},indent=2),flush=True);print('Passes:',passed,flush=True)
 cards=''.join(f'<article><h2>Runtime crop {r["index"]}</h2><p>{r["note"]}</p><img src="baseline_runtime/{r["index"]}.jpg"><img src="candidate_runtime/{r["index"]}.jpg"></article>' for r in checks)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Runtime correction experiment</title><style>body{font:16px system-ui;margin:24px;background:#18212b;color:white}img{width:480px;max-width:48%}article{margin:24px 0}</style><h1>Runtime-context correction experiment</h1><p>Baseline left; candidate right. Yellow: AI-reviewed labels. Related footage development checks, not independent evaluation. Default unchanged.</p><pre>'+json.dumps({k:{n:v['summary'] for n,v in x.items()} for k,x in results.items()},indent=2)+'</pre>'+cards)
if __name__=='__main__':main()
