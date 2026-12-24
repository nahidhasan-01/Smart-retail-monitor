"""Actual fixed-model inference for the Sigmoix Test.mp4 presentation."""
import csv,json,time,shutil,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from run_real_store_videos import crop_windows,merge,sha
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/sigmoix_test_demo_v1';SITE=ROOT/'sites/sigmoix-retail-demo/dist'
WEIGHTS={'person':ROOT/'yolo11n.pt','held_product':ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt','shopping_basket':ROOT/'outputs/experiments/shopping_baskets_v1/training/weights/last.pt'}
COLORS={'person':(255,174,80),'held_product':(47,247,190),'shopping_basket':(60,190,255)}
LABELS={'person':'Person','held_product':'Product','shopping_basket':'Basket (experimental)'}
def main():
 if (OUT/'detections.json').exists():raise ValueError('Refusing to overwrite completed inference')
 OUT.mkdir(exist_ok=True);source=ROOT/'data/raw/Test.mp4';torch.set_num_threads(4)
 models={k:YOLO(str(p)) for k,p in WEIGHTS.items()};assert models['held_product'].names=={0:'held_product'};assert models['shopping_basket'].names=={0:'shopping_basket'}
 plan=dict(source='data/raw/Test.mp4',source_sha256=sha(source),weights={k:dict(path=str(p.relative_to(ROOT)),sha256=sha(p),classes=models[k].names) for k,p in WEIGHTS.items()},confidence=.25,person_imgsz=640,held_product_imgsz=480,basket_imgsz=640,nms_iou=.5,basket_nms_iou=.45,person_tracking='ByteTrack',held_product_search='Unchanged V4 480px person-context windows, no memory',scope='Presentation development run only, basket model experimental. No ownership/action/alert inference.',runner_sha256=sha(Path(__file__)))
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(3));h=int(cap.get(4));declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));writer=cv2.VideoWriter(str(OUT/'annotated_intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h));assert writer.isOpened();rows=[];i=0
 while True:
  ok,frame=cap.read()
  if not ok:break
  start=time.perf_counter();res=models['person'].track(frame,persist=True,tracker='bytetrack.yaml',classes=[0],conf=.25,iou=.5,imgsz=640,device='cpu',verbose=False)[0];people=[];detections=[]
  for box in res.boxes:
   coords=box.xyxy[0].tolist();pid=int(box.id.item()) if box.id is not None else None;conf=float(box.conf.item());people.append([*coords,pid if pid is not None else -1,conf]);detections.append(dict(class_name='person',confidence=conf,box=coords,track_id=pid))
  windows=crop_windows(people,w,h);proposals=[]
  if windows:
   results=models['held_product'].predict([frame[b:d,a:c] for (a,b,c,d),ids in windows],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
   for ((a,b,c,d),ids),result in zip(windows,results):
    data=result.boxes.data.cpu().numpy().copy();data[:,[0,2]]+=a;data[:,[1,3]]+=b;proposals.extend(data.tolist())
  for a,b,c,d,conf,cls in merge(proposals):detections.append(dict(class_name='held_product',confidence=float(conf),box=[float(x) for x in (a,b,c,d)],track_id=None))
  result=models['shopping_basket'].predict(frame,conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0]
  for box in result.boxes:detections.append(dict(class_name='shopping_basket',confidence=float(box.conf.item()),box=box.xyxy[0].tolist(),track_id=None))
  elapsed=(time.perf_counter()-start)*1000
  annotated=frame.copy()
  for det in detections:
   kind=det.pop('class_name');det['class']=kind;box=det['box'];box[0]=max(0.,min(box[0],w-1.));box[1]=max(0.,min(box[1],h-1.));box[2]=min(float(w),max(box[0]+.01,box[2]));box[3]=min(float(h),max(box[1]+.01,box[3]));a,b,c,d=map(round,box);color=COLORS[kind];cv2.rectangle(annotated,(a,b),(c,d),color,2)
   label=f'{LABELS[kind]} {det["confidence"]:.0%}';(tw,th),_=cv2.getTextSize(label,0,.48,1);y=max(65,b-8);cv2.rectangle(annotated,(a,y-th-6),(min(w,a+tw+8),y+4),(15,20,24),-1);cv2.putText(annotated,label,(a+4,y),0,.48,color,1,cv2.LINE_AA)
  cv2.rectangle(annotated,(0,0),(w,48),(13,16,19),-1);cv2.putText(annotated,'SIGMOIX AI  /  RETAIL VISION',(18,30),0,.72,(190,247,47),2,cv2.LINE_AA);cv2.putText(annotated,'DEVELOPMENT DEMO',(w-239,29),0,.51,(230,235,238),1,cv2.LINE_AA)
  writer.write(annotated);rows.append(dict(frame=i,time=round(i/fps,6),detections=detections,inference_ms=round(elapsed,3),product_windows=[list(b) for b,ids in windows]))
  if i in (0,72,120):cv2.imwrite(str(OUT/f'annotated_{i:04}.jpg'),annotated,[cv2.IMWRITE_JPEG_QUALITY,95])
  i+=1
  if i%60==0:print(f'Processed {i}/{declared}',flush=True)
 cap.release();writer.release();assert i==declared
 data=dict(fps=fps,width=w,height=h,total_frames=i,frames=rows);(OUT/'detections.json').write_text(json.dumps(data,indent=2));(SITE/'data/detections.json').write_text(json.dumps(data,separators=(',',':')));shutil.copy2(OUT/'review/0072.jpg',SITE/'assets/poster.jpg');assert sha(source)==plan['source_sha256']
 for kind,p in WEIGHTS.items():assert sha(p)==plan['weights'][kind]['sha256']
 print(json.dumps(dict(frames=i,detections={k:sum(d['class']==k for r in rows for d in r['detections']) for k in WEIGHTS}),indent=2),flush=True)
if __name__=='__main__':main()
