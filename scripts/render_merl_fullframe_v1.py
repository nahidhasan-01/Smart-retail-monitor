"""Diagnostic candidate clips: visible detections only, no action/contact inference."""
import csv,json
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
EXP=ROOT/'outputs/experiments/merl_fullframe_v1'
OUT=ROOT/'outputs/merl_fullframe_v1'

def main():
 if OUT.exists():raise ValueError('Refusing overwrite videos')
 report=json.loads((EXP/'report.json').read_text());weight=ROOT/report['candidate']
 if sha(weight)!=report['candidate_sha256']:raise ValueError('Changed weights')
 OUT.mkdir();(OUT/'clips').mkdir();torch.set_num_threads(4);model=YOLO(str(weight))
 windows=json.loads((ROOT/'scripts/annotations/merl_events_v1.json').read_text())['windows']
 plan=dict(candidate_sha256=sha(weight),renderer_sha256=sha(Path(__file__)),inference=dict(imgsz=960,conf=.25,iou=.45),scope='Diagnostic frames only: candidate does not infer shelf contact, release, ownership, or events. Existing frozen event-window selection; no new tuning. Pipeline defaults unchanged.',source_hashes={w['source']:w['source_sha256'] for w in windows})
 (OUT/'render_plan.json').write_text(json.dumps(plan,indent=2));rendered=[]
 for window in windows:
  if sha(ROOT/window['source'])!=window['source_sha256']:raise ValueError('Changed raw source')
  stem=Path(window['source']).stem;file=OUT/'clips'/f'{stem}.mp4';cap=cv2.VideoCapture(str(ROOT/window['source']));writer=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),30,(920,680));f=0;count=0;rows=[]
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open video')
  while f<=window['end_frame']:
   ok,im=cap.read()
   if not ok:raise ValueError('Early raw end')
   if f>=window['start_frame']:
    pred=model.predict(im,conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)[0]
    for a,b,c,d,confidence,cls in pred.boxes.data.tolist():
     kind='visible_hand' if int(cls)==0 else 'handled_product';color=(255,180,30) if int(cls)==0 else (40,240,80)
     rows.append(dict(frame=f,kind=kind,confidence=confidence,x1=a,y1=b,x2=c,y2=d));x,y,z,t=map(round,[a,b,c,d]);cv2.rectangle(im,(x,y),(z,t),color,2);cv2.putText(im,f'{kind} {confidence:.2f}',(x,max(105,y-5)),0,.4,color,1)
    cv2.rectangle(im,(0,0),(919,91),(20,20,20),-1)
    for y,text in [(20,f'EXPERIMENTAL FULL-FRAME DETECTOR | {stem} frame {f}'),(42,'Blue: hand | green: handled product | boxes are predictions'),(63,'Contact / release / pickup / return: NOT INFERRED'),(84,'Small AI-labelled development experiment; missed/false detections possible')]:cv2.putText(im,text,(10,y),0,.46,(0,220,255),1)
    writer.write(im);count+=1
    if count in (1,100):cv2.imwrite(str(OUT/f'{stem}_{f}.jpg'),im)
   f+=1
  cap.release();writer.release();check=cv2.VideoCapture(str(file));n=0
  while True:
   ok,im=check.read()
   if not ok:break
   if im.shape!=(680,920,3):raise ValueError('Bad output shape')
   n+=1
  check.release()
  if n!=count or count!=window['end_frame']-window['start_frame']+1:raise ValueError('Incomplete render')
  with (OUT/f'{stem}_detections.csv').open('w',newline='') as f:
   fields=['frame','kind','confidence','x1','y1','x2','y2','source_width','source_height'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(dict(**r,source_width=920,source_height=680) for r in rows)
  rendered.append(dict(source=window['source'],file=str(file.relative_to(OUT)),verified_frames=n,detections=len(rows),start_frame=window['start_frame'],end_frame=window['end_frame']));print(stem,n,'verified frames',flush=True)
 (OUT/'render_report.json').write_text(json.dumps(dict(status='passed',videos=rendered,verified_frames=sum(r['verified_frames'] for r in rendered),candidate_sha256=sha(weight),default_changed=False),indent=2))
if __name__=='__main__':main()
