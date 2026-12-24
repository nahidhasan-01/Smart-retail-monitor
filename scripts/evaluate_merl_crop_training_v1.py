"""Frozen comparisons and diagnostic clips for crop-trained joint detector."""
import json,cv2,torch,time,html
from pathlib import Path
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_tiled_inference import predict_detail,SETTINGS
from report_real_store_video_run import score,total_scores
from merl_crop_training_v1 import BASE,OUT,DATA
RESULT=ROOT/'outputs/merl_crop_training_v1'
LABEL=ROOT/'scripts/annotations/merl_crop_training_v1_checks.json'
CHECKPOINT=OUT/'training/weights/last.pt'

def freeze():
 rows=json.loads(LABEL.read_text())['rows'];train=json.loads((DATA/'manifest.json').read_text())['rows'];subjects={r['subject'] for r in train}
 assert not subjects & {r['subject'] for r in rows}
 for r in rows:
  assert sha(ROOT/r['source'])==r['source_sha256'] and sha(ROOT/r['image_path'])==r['image_sha256']
  for k in ['hands','products']:
   for a,b,c,d in r[k]:assert 0<=a<c<=920 and 0<=b<d<=680
 path=OUT/'evaluation_plan.json'
 if path.exists():raise ValueError('Refuse refreeze')
 path.write_text(json.dumps(dict(labels_sha256=sha(LABEL),runner_sha256=sha(Path(__file__)),inference_sha256=sha(ROOT/'scripts/merl_tiled_inference.py'),settings=SETTINGS,training_subjects=sorted(subjects),new_check_subjects=['2','6','9'],fixed_video_windows={'2':[2807,2897],'6':[1855,1945],'9':[2762,2852]},gate='On new checks, tiled crop-trained product TP strictly greater, product FP no greater; hands TP no lower and FP no greater than original tiled model. Diagnostic only, no defaults promoted. Old 36-frame tile cohort reported separately as consumed development regression.',small_product_area=1600,scope='AI references only, small same-camera development sample. No final accuracy/contact/release claim.'),indent=2))
 print('Evaluation frozen',flush=True)

def draw(im,pred,label):
 pic=im.copy()
 for r in pred:
  a,b,c,d=map(round,r['box']);color=(70,230,70) if r['class_id']==1 else (255,180,50);cv2.rectangle(pic,(a,b),(c,d),color,2);cv2.putText(pic,f'{r["class_id"]} {r["confidence"]:.2f}',(a,max(100,b-3)),0,.4,color,1)
 cv2.rectangle(pic,(0,0),(919,58),(20,20,20),-1);cv2.putText(pic,label,(8,22),0,.5,(255,255,255),1);cv2.putText(pic,'Blue: visible hand | green: handled product | no action inference',(8,45),0,.45,(255,255,255),1)
 return pic

def evaluate():
 torch.set_num_threads(4);plan=json.loads((OUT/'evaluation_plan.json').read_text());assert sha(LABEL)==plan['labels_sha256'] and sha(Path(__file__))==plan['runner_sha256']
 assert sha(BASE)==json.loads((OUT/'plan.json').read_text())['baseline_sha256']
 new=json.loads(LABEL.read_text())['rows'];old=json.loads((ROOT/'scripts/annotations/merl_tile_review_v1.json').read_text());old=old['rows'] if isinstance(old,dict) else old
 models={'original':YOLO(str(BASE)),'crop_trained':YOLO(str(CHECKPOINT))};results=[]
 for cohort,rows in [('new_check',new),('prior_development',old)]:
  for r in rows:
   im=cv2.imread(str(ROOT/r['image_path']));record=dict(cohort=cohort,subject=r['subject'],frame=r['frame'],counts={},details={})
   for mode,model in models.items():
    detail=predict_detail(model,im);record['details'][mode]=detail
    for method,key in [('full','full'),('tiles','candidate')]:
     counts={}
     for cls,kind,flag in [(0,'hands','hand_complete'),(1,'products','product_complete')]:
      if r[flag]:counts[kind]=score(r[kind],[(p['box'],p['confidence']) for p in detail[key] if p['class_id']==cls])
     record['counts'][mode+'_'+method]=counts
   if cohort=='new_check':
    pic=cv2.hconcat([draw(im,record['details'][m]['candidate'],f'{m} full + tiles | S{r["subject"]} f{r["frame"]}') for m in models]);cv2.imwrite(str(RESULT/f'comparison_{r["subject"]}_{r["frame"]}.jpg'),pic)
   results.append(record)
 summaries={}
 for cohort in ('new_check','prior_development'):
  summaries[cohort]={}
  for mode in ('original_full','original_tiles','crop_trained_full','crop_trained_tiles'):
   summaries[cohort][mode]={kind:total_scores([dict(v=r['counts'][mode][kind]) for r in results if r['cohort']==cohort and kind in r['counts'][mode]],'v') for kind in ('hands','products')}
 b=summaries['new_check']['original_tiles'];c=summaries['new_check']['crop_trained_tiles'];passed=c['products']['tp']>b['products']['tp'] and all(c[k]['fp']<=b[k]['fp'] and c[k]['tp']>=b[k]['tp'] for k in ('hands','products'))
 report=dict(summary=summaries,passes_development_gate=passed,default_changed=False,human_verified=False,independent_evaluation=False,weight_sha256=sha(CHECKPOINT),labels_sha256=sha(LABEL),rows=results)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(summaries),flush=True)
 for s, (lo,hi) in plan['fixed_video_windows'].items():
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{s}_1_crop.mp4';cap=cv2.VideoCapture(str(source));writer=cv2.VideoWriter(str(RESULT/f'{s}_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1840,680));assert writer.isOpened();f=0;exports=[]
  while f<=hi:
   ok,im=cap.read()
   if not ok:raise ValueError('Source short')
   if f>=lo:
    panels=[]
    for mode,model in models.items():
     detail=predict_detail(model,im);panels.append(draw(im,detail['candidate'],f'{mode} | S{s} frame {f}'));exports.append(dict(frame=f,mode=mode,predictions=detail['candidate']))
    writer.write(cv2.hconcat(panels))
   f+=1
  cap.release();writer.release();(RESULT/f'{s}_detections.json').write_text(json.dumps(exports,indent=2))
  cap=cv2.VideoCapture(str(RESULT/f'{s}_comparison.mp4'));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   assert im.shape[:2]==(680,1840);n+=1
  cap.release();assert n==hi-lo+1;print('Verified clip',s,n,flush=True)
 body='<h1>Crop-trained MERL detector experiment</h1><p>AI-reviewed development references only. Defaults unchanged. Left: original model with tiles. Right: crop-trained model with identical tiles. No contact/action recognition.</p><pre>'+html.escape(json.dumps(summaries,indent=2))+'</pre>'
 for s in plan['fixed_video_windows']:body+=f'<h2>Subject {s}</h2><video controls width="100%" src="{s}_comparison.mp4"></video><p><a href="{s}_comparison.mp4">Open video</a></p>'
 for r in new:body+=f'<p>S{r["subject"]} f{r["frame"]}: {html.escape(r["note"])} (hand complete={r["hand_complete"]}, product complete={r["product_complete"]})</p><img width="100%" src="comparison_{r["subject"]}_{r["frame"]}.jpg">'
 (RESULT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL crop training</title>'+body)
if __name__=='__main__':
 import sys
 freeze() if sys.argv[1]=='freeze' else evaluate()
