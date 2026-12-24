"""Fixed-epoch joint hand/handled-product full-frame experiment, seen-subject checks."""
import json,os
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
from report_real_store_video_run import score,total_scores
DATA=ROOT/'data/retail/merl_fullframe_v1'
OUT=ROOT/'outputs/experiments/merl_fullframe_v1'
BASELINE=ROOT/'outputs/models/aisle_products_v5_selected.pt'

def assess(model,rows,mode):
 results=[];(OUT/mode).mkdir()
 for r in rows:
  im=cv2.imread(str(ROOT/r['image_path']));hand=[];product=[]
  if mode=='baseline':
   p=model.predict(im[330:680],conf=.25,iou=.25,imgsz=960,device='cpu',verbose=False)[0]
   product=[([a,b+330,c,d+330],confidence) for a,b,c,d,confidence,cls in p.boxes.data.tolist()]
  else:
   p=model.predict(im,conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)[0]
   for a,b,c,d,confidence,cls in p.boxes.data.tolist():(hand if int(cls)==0 else product).append(([a,b,c,d],confidence))
  counts={}
  if r['hand_complete'] and mode!='baseline':counts['hands']=score(r['hands'],hand)
  if r['product_complete']:counts['products']=score(r['products'],product)
  record=dict(subject=r['subject'],source=r['source'],frame=r['frame'],counts=counts,hand_predictions=hand,product_predictions=product);results.append(record)
  pic=im.copy()
  for kind,pred,color in [('hands',hand,(255,180,30)),('products',product,(40,240,80))]:
   for box,confidence in pred:
    a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),color,2);cv2.putText(pic,f'{kind} {confidence:.2f}',(a,max(100,b-4)),0,.4,color,1)
  for kind,complete in [('hands',r['hand_complete']),('products',r['product_complete'])]:
   if complete:
    for box in r[kind]:a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),(0,220,255),1)
  cv2.rectangle(pic,(0,0),(919,65),(20,20,20),-1)
  for y,text in [(22,f'{mode.upper()} | S{r["subject"]} frame{r["frame"]} | AI reference yellow'),(45,'Blue hand / green handled product | no contact or action prediction')]:cv2.putText(pic,text,(10,y),0,.46,(0,220,255),1)
  cv2.imwrite(str(OUT/mode/f'{r["subject"]}_{r["frame"]:06}.jpg'),pic)
 pooled={}
 for kind in ('hands','products'):
  subset=[dict(counts=r['counts'][kind]) for r in results if kind in r['counts']]
  if subset:pooled[kind]=total_scores(subset,'counts')
 return dict(summary=pooled,rows=results)

def main():
 if OUT.exists():raise ValueError('Refusing overwrite experiment')
 manifest=json.loads((DATA/'frames.json').read_text());validate(manifest['train'],manifest['checks']);OUT.mkdir(parents=True);torch.set_num_threads(4)
 frozen={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()}
 plan=dict(settings=dict(epochs=30,imgsz=960,batch=4,seed=42,device='cpu',confidence=.25,candidate_nms_iou=.45,baseline_nms_iou=.25,matching_iou=.5,optimizer='AdamW',lr0=.001),input_hashes=frozen,warmstart_sha256=sha(ROOT/'yolo11n.pt'),baseline_sha256=sha(BASELINE),annotation_sha256=sha(ROOT/'scripts/annotations/merl_fullframe_v1.json'),prior_contact_annotation_sha256=sha(ROOT/'scripts/annotations/merl_contact_pilot_v1.json'),code_sha256=sha(Path(__file__)),validator_sha256=sha(ROOT/'scripts/merl_fullframe_data.py'),checkpoint='last.pt after fixed30 epochs; no check-set checkpoint selection',criteria='Hands precision>=0.5 and recall>=0.25 on complete hand-check frames; products TP>=baseline and FP<=baseline, with TP strictly improved or FP strictly reduced. Otherwise keep candidate out of association/event pipeline.',split=manifest['split'],scope='Tiny subject-separated same-camera AI development check. No human verification or independent accuracy claim. Contact/release not supervised. No defaults changed.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));baseline=assess(YOLO(str(BASELINE)),manifest['checks'],'baseline');(OUT/'baseline.json').write_text(json.dumps(baseline,indent=2));print('Baseline',baseline['summary'],flush=True)
 model=YOLO(str(ROOT/'yolo11n.pt'))
 def progress(trainer):
  (OUT/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=30,status='training')))
 model.add_callback('on_train_epoch_end',progress)
 model.train(data=str(DATA/'fit_only.yaml'),epochs=30,patience=0,imgsz=960,batch=4,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',lr0=.001,mosaic=.25,close_mosaic=5,degrees=15,translate=.08,scale=.15,fliplr=.5,flipud=.5,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 candidate=OUT/'training/weights/last.pt';after=assess(YOLO(str(candidate)),manifest['checks'],'candidate');b=baseline['summary']['products'];c=after['summary']['products'];h=after['summary']['hands'];passed=h['precision']>=.5 and h['recall']>=.25 and c['tp']>=b['tp'] and c['fp']<=b['fp'] and (c['tp']>b['tp'] or c['fp']<b['fp'])
 for path,digest in frozen.items():
  if sha(ROOT/path)!=digest:raise ValueError('Frozen input changed')
 if sha(BASELINE)!=plan['baseline_sha256']:raise ValueError('Baseline changed')
 result=dict(status='complete',candidate=str(candidate.relative_to(ROOT)),candidate_sha256=sha(candidate),baseline=baseline,candidate_checks=after,passes_development_criteria=passed,default_changed=False,contact_accuracy=None,human_verified=False,independent_evaluation=False)
 (OUT/'report.json').write_text(json.dumps(result,indent=2));(OUT/'progress.json').write_text(json.dumps(dict(epoch=30,epochs=30,status='complete')));print(json.dumps(dict(baseline=b,candidate_products=c,candidate_hands=h,passes=passed),indent=2),flush=True)
if __name__=='__main__':main()
