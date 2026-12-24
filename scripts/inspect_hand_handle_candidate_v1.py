"""Record all candidate Test predictions for inspection; never update the site."""
import json
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO
from run_real_store_videos import merge, sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/hand_handle_correction_v1/full_clip'

def main():
 if OUT.exists():raise ValueError('Refusing overwrite')
 experiment=ROOT/'outputs/experiments/hand_handle_correction_v1'
 checkpoint=json.loads((experiment/'checkpoint.json').read_text())
 weight=ROOT/checkpoint['path'];source=ROOT/'data/raw/Test.mp4'
 plan=json.loads((experiment/'plan.json').read_text())
 assert sha(weight)==checkpoint['sha256']
 assert sha(source)==plan['input_hashes']['data/raw/Test.mp4']
 original=json.loads((ROOT/'outputs/sigmoix_test_demo_v1/detections.json').read_text())
 torch.set_num_threads(4);cv2.setNumThreads(4);model=YOLO(str(weight));OUT.mkdir()
 cap=cv2.VideoCapture(str(source));rows=[]
 for i,old in enumerate(original['frames']):
  ok,frame=cap.read();assert ok
  windows=old['product_windows'];proposals=[]
  if windows:
   predictions=model.predict([frame[b:d,a:c] for a,b,c,d in windows],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
   for (a,b,c,d),p in zip(windows,predictions):
    data=p.boxes.data.cpu().numpy().copy();data[:,[0,2]]+=a;data[:,[1,3]]+=b;proposals.extend(data.tolist())
  detections=[]
  for a,b,c,d,confidence,cls in merge(proposals):
   box=[max(0.,min(float(a),1279.)),max(0.,min(float(b),719.)),min(1280.,float(c)),min(720.,float(d))]
   detections.append(dict(box=box,confidence=float(confidence),**{'class':'held_product'}))
  rows.append(dict(frame=i,time=old['time'],product_windows=windows,detections=detections))
  if i in [0,24,72,96,174,186]:
   for det in detections:
    a,b,c,d=map(round,det['box']);cv2.rectangle(frame,(a,b),(c,d),(50,220,80),2);cv2.putText(frame,f"product {det['confidence']:.0%}",(a,max(24,b-6)),0,.6,(50,220,80),2)
   cv2.putText(frame,'EXPERIMENTAL / NOT PROMOTED',(14,32),0,.7,(20,20,240),2);cv2.imwrite(str(OUT/f'{i:04}.jpg'),frame)
 assert not cap.read()[0];cap.release();assert len(rows)==240
 result=dict(source='data/raw/Test.mp4',source_sha256=sha(source),model=checkpoint,frames=rows,
  scope='Full-clip candidate diagnostic. Current candidate failed the overall regression gate; not a replacement model. No exhaustive frame labels or independent accuracy.')
 (OUT/'detections.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(dict(frames=len(rows),product_detection_rows=sum(len(r['detections']) for r in rows),
  first_two_seconds_detection_rows=sum(len(r['detections']) for r in rows[:48])),indent=2))

if __name__=='__main__':main()
