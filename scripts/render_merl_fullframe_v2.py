"""Side-by-side diagnostic sequences: frozen v1 and v2 detector settings."""
import csv,json
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
EXP=ROOT/'outputs/experiments/merl_fullframe_v2';OUT=ROOT/'outputs/merl_fullframe_v2'
WINDOWS=[('27',2287,2587),('28',1661,1961),('29',2533,2833)]

def draw(im,pred,title,frame):
 im=im.copy()
 for a,b,c,d,confidence,cls in pred:
  kind='hand' if int(cls)==0 else 'product';color=(255,180,30) if int(cls)==0 else (40,240,80);x,y,z,t=map(round,(a,b,c,d));cv2.rectangle(im,(x,y),(z,t),color,2);cv2.putText(im,f'{kind} {confidence:.2f}',(x,max(110,y-4)),0,.4,color,1)
 cv2.rectangle(im,(0,0),(919,94),(20,20,20),-1)
 for y,text in [(21,f'{title} | raw frame{frame}'),(43,'Blue hand / green handled product | detector predictions'),(65,'Contact, release, ownership and actions: NOT INFERRED'),(86,'Experimental AI-labelled development comparison; no default change')]:cv2.putText(im,text,(10,y),0,.45,(0,220,255),1)
 return im

def main():
 if OUT.exists():raise ValueError('Refusing overwrite comparison')
 report=json.loads((EXP/'report.json').read_text());weight=ROOT/report['weight'];baseline=ROOT/'outputs/experiments/merl_fullframe_v1/training/weights/last.pt';trainplan=json.loads((EXP/'plan.json').read_text())
 if sha(weight)!=report['weight_sha256'] or sha(baseline)!=trainplan['baseline_and_warmstart_sha256']:raise ValueError('Changed checkpoint')
 OUT.mkdir();(OUT/'clips').mkdir();torch.set_num_threads(4);models={'baseline':YOLO(str(baseline)),'candidate':YOLO(str(weight))}
 plan=dict(windows=WINDOWS,baseline_sha256=sha(baseline),candidate_sha256=sha(weight),settings=dict(imgsz=960,conf=.25,nms_iou=.45),renderer_sha256=sha(Path(__file__)),source_hashes={f'data/MERL_Shopping_Dataset/videos/{s}_1_crop.mp4':sha(ROOT/f'data/MERL_Shopping_Dataset/videos/{s}_1_crop.mp4') for s,a,b in WINDOWS},scope='Prediction-free interaction windows chosen for check enrichment; full subject videos excluded from training. Diagnostic detections only, no dense GT or event/ownership labels. No gap filling or tracking IDs.')
 (OUT/'render_plan.json').write_text(json.dumps(plan,indent=2));results=[]
 for subject,start,end in WINDOWS:
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';cap=cv2.VideoCapture(str(source));file=OUT/'clips'/f'{subject}_comparison.mp4';writer=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),30,(1840,680));f=0;n=0;exports=[]
  if not writer.isOpened():raise ValueError('Writer unavailable')
  while f<=end:
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f>=start:
    pics=[]
    for mode,model in models.items():
     pred=model.predict(im,conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)[0].boxes.data.tolist()
     for a,b,c,d,confidence,cls in pred:exports.append(dict(mode=mode,subject=subject,frame=f,kind='visible_hand' if int(cls)==0 else 'handled_product',confidence=confidence,x1=a,y1=b,x2=c,y2=d))
     pics.append(draw(im,pred,'V1 BASELINE' if mode=='baseline' else 'V2 CANDIDATE',f))
    picture=cv2.hconcat(pics);writer.write(picture);n+=1
    if f in (start,(start+end)//2,end):cv2.imwrite(str(OUT/f'{subject}_{f}.jpg'),picture)
   f+=1
  cap.release();writer.release();check=cv2.VideoCapture(str(file));decoded=0
  while True:
   ok,im=check.read()
   if not ok:break
   if im.shape!=(680,1840,3):raise ValueError('Wrong comparison dimensions')
   decoded+=1
  check.release()
  if decoded!=n or n!=end-start+1:raise ValueError('Incomplete output')
  with (OUT/f'{subject}_detections.csv').open('w',newline='') as stream:
   w=csv.DictWriter(stream,fieldnames=['mode','subject','frame','kind','confidence','x1','y1','x2','y2']);w.writeheader();w.writerows(exports)
  results.append(dict(subject=subject,source=str(source.relative_to(ROOT)),file=str(file.relative_to(OUT)),start_frame=start,end_frame=end,verified_frames=decoded,observations=len(exports)));print(subject,n,'verified frames',flush=True)
 (OUT/'render_report.json').write_text(json.dumps(dict(status='passed',videos=results,verified_frames=sum(r['verified_frames'] for r in results),default_changed=False),indent=2))
if __name__=='__main__':main()
