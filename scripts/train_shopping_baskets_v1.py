"""Fixed first basket-detector trial; held-out images never enter trainer validation."""
import json,cv2,torch,yaml,html
from pathlib import Path
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
DATA=ROOT/'data/retail/shopping_baskets_audit_v1';EXP=ROOT/'outputs/experiments/shopping_baskets_v1';OUT=ROOT/'outputs/shopping_baskets_v1';BASE=ROOT/'yolo11n.pt'

def assess(model,rows,split):
 folder=OUT/split;folder.mkdir(parents=True);results=[]
 for r in rows:
  im=cv2.imread(str(DATA/r['image']));h,w=im.shape[:2];gt=[[a*w,b*h,c*w,d*h] for a,b,c,d in r['boxes_xyxy_normalized']];p=model.predict(im,conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0];pred=[(v[:4],v[4]) for v in p.boxes.data.tolist()];counts=score(gt,pred)
  results.append(dict(index=r['index'],group=r['group'],image=r['image'],targets=gt,predictions=pred,counts=counts,negative_fp=counts['fp'] if not gt else 0))
  pic=p.plot()
  for a,b,c,d in gt:cv2.rectangle(pic,(round(a),round(b)),(round(c),round(d)),(0,220,255),max(1,round(w/600)))
  cv2.imwrite(str(folder/f'{r["index"]:03}.jpg'),pic)
 summary=total_scores(results,'counts');summary.update(negative_images=sum(not r['targets'] for r in results),negative_fp=sum(r['negative_fp'] for r in results));return dict(summary=summary,rows=results)

def main():
 if EXP.exists() or OUT.exists():raise ValueError('Refuse overwrite experiment')
 reservation=json.loads((ROOT/'outputs/basket_annotation_audit_v1/reservation.json').read_text())
 for p,digest in reservation['input_hashes'].items():assert sha(ROOT/p)==digest
 manifest=json.loads((DATA/'manifest.json').read_text());rows=manifest['rows'];groups={}
 for r in rows:
  if r['group'] in groups:assert groups[r['group']]==r['split']
  groups[r['group']]=r['split']
 EXP.mkdir(parents=True);OUT.mkdir();torch.set_num_threads(4);config=EXP/'fit_only.yaml';config.write_text(yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/train',names={0:'shopping_basket'})))
 plan=dict(settings=dict(epochs=40,imgsz=640,batch=4,seed=42,optimizer='AdamW',lr0=.001,conf=.25,nms_iou=.45,match_iou=.5),warm_start=str(BASE.relative_to(ROOT)),warm_start_sha256=sha(BASE),input_hashes=reservation['input_hashes'],runner_sha256=sha(Path(__file__)),matching_sha256=sha(ROOT/'scripts/report_real_store_video_run.py'),checkpoint='last.pt after fixed40 epochs; no held-out checkpoint/threshold selection',criteria='Validation AND test each precision>=0.8, recall>=0.7, zero false boxes on their complete negative images. All required. Small provisional AI-labelled photo checks, not independent store-video accuracy. No automatic production promotion.',scope='First shopping-basket detector. No previous basket-specific baseline. COCO generic model has no equivalent target class. No hand, person, product placement or ownership outputs from basket model.',trainer_validation='Aliases train images, fit-only; held-out validation/test accessed only after final checkpoint frozen.',conditional_demo='Only if gate passes: separate experimental combined overlay using stored person/product predictions plus new full-frame basket predictions. No default change. Existing videos have no exhaustive basket GT.',default_changed=False)
 (EXP/'plan.json').write_text(json.dumps(plan,indent=2));model=YOLO(str(BASE))
 def progress(trainer):(EXP/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=40)))
 model.add_callback('on_train_epoch_end',progress)
 model.train(data=str(config),epochs=40,patience=0,imgsz=640,batch=4,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',lr0=.001,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,val=False,project=str(EXP),name='training')
 weight=EXP/'training/weights/last.pt';checkpoint=dict(weight=str(weight.relative_to(ROOT)),sha256=sha(weight),selection='fixed_final40epochs');(EXP/'checkpoint.json').write_text(json.dumps(checkpoint,indent=2));model=YOLO(str(weight));assert model.names=={0:'shopping_basket'}
 (EXP/'evaluation_started.json').write_text(json.dumps(dict(checkpoint_sha256=checkpoint['sha256'],plan_sha256=sha(EXP/'plan.json'))))
 results={split:assess(model,[r for r in rows if r['split']==split],split) for split in ('val','test')};passed=all(r['summary']['precision']>=.8 and r['summary']['recall']>=.7 and r['summary']['negative_fp']==0 for r in results.values())
 report=dict(status='complete',results=results,passes_fixed_gate=passed,checkpoint=checkpoint,human_verified=False,independent_store_evaluation=False,default_changed=False)
 for p,digest in plan['input_hashes'].items():assert sha(ROOT/p)==digest
 assert sha(BASE)==plan['warm_start_sha256'];(EXP/'report.json').write_text(json.dumps(report,indent=2));print('FINAL',json.dumps(dict(results={s:r['summary'] for s,r in results.items()},passed=passed)),flush=True)
 body='<h1>First basket-detector experiment</h1><p>Predicted basket boxes with yellow AI references. Provisional web-photo evaluation only; no independent store-video accuracy. Defaults unchanged. Fixed final checkpoint.</p><pre>'+html.escape(json.dumps({s:r['summary'] for s,r in results.items()},indent=2))+'</pre><p>Fixed gate passed: '+str(passed)+'</p>'
 for split,result in results.items():
  body+='<h2>'+split+'</h2>'
  for r in result['rows']:body+=f'<p>Image{r["index"]}: TP{r["counts"]["tp"]} FP{r["counts"]["fp"]} FN{r["counts"]["fn"]}</p><img loading="lazy" style="max-width:100%;max-height:700px" src="{split}/{r["index"]:03}.jpg">'
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Basket detector results</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}</style>'+body)
if __name__=='__main__':main()
