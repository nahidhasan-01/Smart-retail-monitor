"""Frozen v2 expansion trial: fixed checkpoint, new whole-subject checks, no retuning."""
import json
from pathlib import Path
from collections import defaultdict
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
from report_real_store_video_run import score,total_scores
DATA=ROOT/'data/retail/merl_fullframe_v2';OUT=ROOT/'outputs/experiments/merl_fullframe_v2'
BASELINE=ROOT/'outputs/experiments/merl_fullframe_v1/training/weights/last.pt'

def assess(model,rows,mode):
 results=[];folder=OUT/mode;folder.mkdir()
 for r in rows:
  im=cv2.imread(str(ROOT/r['image_path']));pred={'hands':[],'products':[]};p=model.predict(im,conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)[0]
  for a,b,c,d,confidence,cls in p.boxes.data.tolist():pred['hands' if int(cls)==0 else 'products'].append(([a,b,c,d],confidence))
  counts={}
  for kind,flag in [('hands','hand_complete'),('products','product_complete')]:
   if r[flag]:counts[kind]=score(r[kind],pred[kind])
  results.append(dict(subject=r['subject'],source=r['source'],frame=r['frame'],counts=counts,predictions=pred))
  pic=im.copy()
  for kind,color in [('hands',(255,180,30)),('products',(40,240,80))]:
   for box,confidence in pred[kind]:
    a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),color,2);cv2.putText(pic,f'{kind} {confidence:.2f}',(a,max(105,b-4)),0,.4,color,1)
   if r['hand_complete' if kind=='hands' else 'product_complete']:
    for box in r[kind]:a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),(0,220,255),1)
  cv2.rectangle(pic,(0,0),(919,69),(20,20,20),-1)
  for y,text in [(21,f'{mode.upper()} | S{r["subject"]} f{r["frame"]} | provisional AI references yellow'),(43,f'Scored classes: {list(counts)} | incomplete classes ignored'),(64,'Blue hand / green handled product | no contact or action inference')]:cv2.putText(pic,text,(10,y),0,.45,(0,220,255),1)
  cv2.imwrite(str(folder/f'{r["subject"]}_{r["frame"]:06}.jpg'),pic)
 def summarize(records):
  out={}
  for kind in ('hands','products'):
   subset=[dict(counts=r['counts'][kind]) for r in records if kind in r['counts']]
   if subset:
    v=total_scores(subset,'counts');v['f1']=2*v['precision']*v['recall']/max(1e-12,v['precision']+v['recall']);out[kind]=v
  return out
 return dict(summary=summarize(results),by_subject={s:summarize([r for r in results if r['subject']==s]) for s in sorted({r['subject'] for r in results})},rows=results)

def main():
 if OUT.exists():raise ValueError('Refuse overwrite experiment')
 manifest=json.loads((DATA/'frames.json').read_text());validate(manifest['train'],manifest['checks']);OUT.mkdir(parents=True);torch.set_num_threads(4)
 frozen={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()};sources={r['source']:r['source_sha256'] for r in manifest['train']+manifest['checks']};images={r['image_path']:r['image_sha256'] for r in manifest['train']+manifest['checks']}
 plan=dict(input_hashes=frozen,source_hashes=sources,image_hashes=images,baseline_and_warmstart_sha256=sha(BASELINE),annotation_sha256=sha(ROOT/'scripts/annotations/merl_fullframe_v2.json'),audit_sha256=sha(ROOT/'scripts/annotations/merl_fullframe_v2_audit.json'),runner_sha256=sha(Path(__file__)),validator_sha256=sha(ROOT/'scripts/merl_fullframe_data.py'),settings=dict(epochs=40,imgsz=960,batch=4,lr0=.0007,optimizer='AdamW',seed=42,conf=.25,nms_iou=.45,match_iou=.5),checkpoint='Final last.pt after fixed40 epochs only; no check-set checkpoint or threshold selection.',criteria='Hands precision>=0.6, recall>=0.4; products precision>=0.6, recall>=0.4; both class F1>=v1 baseline and at least one F1 strictly improved. Within each check subject, recall of any class with targets must not decrease. Development gate only; no default promotion.',split=manifest['split'],scope='Same-camera provisional AI labels. New checks27-29 never trained in either joint model. Check selection enriched from raw shelf-interaction footage before inference, not natural event prevalence. Reserved35-41 unused. No contact/release supervision or independent final accuracy.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));before=assess(YOLO(str(BASELINE)),manifest['checks'],'baseline');(OUT/'baseline.json').write_text(json.dumps(before,indent=2));print('BASELINE',before['summary'],flush=True)
 model=YOLO(str(BASELINE))
 def progress(trainer):(OUT/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=40,status='training')))
 model.add_callback('on_train_epoch_end',progress)
 model.train(data=str(DATA/'fit_only.yaml'),epochs=40,patience=0,imgsz=960,batch=4,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',lr0=.0007,mosaic=.25,close_mosaic=5,degrees=15,translate=.08,scale=.15,fliplr=.5,flipud=.5,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 weight=OUT/'training/weights/last.pt';after=assess(YOLO(str(weight)),manifest['checks'],'candidate');b=before['summary'];c=after['summary'];passed=all(c[k]['precision']>=.6 and c[k]['recall']>=.4 and c[k]['f1']>=b[k]['f1'] for k in ('hands','products')) and any(c[k]['f1']>b[k]['f1'] for k in ('hands','products'))
 for s,metrics in before['by_subject'].items():
  for k,v in metrics.items():
   if v['tp']+v['fn']>0:passed &= after['by_subject'][s][k]['recall']>=v['recall']
 for p,digest in {**frozen,**sources,**images}.items():
  if sha(ROOT/p)!=digest:raise ValueError('Frozen input/source changed')
 if sha(BASELINE)!=plan['baseline_and_warmstart_sha256']:raise ValueError('Original checkpoint changed')
 result=dict(status='complete',baseline=before,candidate=after,weight=str(weight.relative_to(ROOT)),weight_sha256=sha(weight),passes_development_gate=bool(passed),default_changed=False,independent_evaluation=False,human_verified=False,contact_accuracy=None)
 (OUT/'report.json').write_text(json.dumps(result,indent=2));(OUT/'progress.json').write_text(json.dumps(dict(epoch=40,epochs=40,status='complete')));print('RESULT',json.dumps(dict(baseline=b,candidate=c,passed=bool(passed))),flush=True)
if __name__=='__main__':main()
