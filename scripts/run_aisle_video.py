"""Run separate person and aisle-product trackers; export full-frame coordinates."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time
import cv2
import torch
from ultralytics import YOLO
from products import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--model',type=Path,required=True,help='Trained product weights')
    parser.add_argument('--conf',type=float,default=0.25)
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--product-conf',type=float,help='Product confidence; defaults to --conf')
    parser.add_argument('--product-iou',type=float,default=0.7,help='Product duplicate suppression IoU')
    parser.add_argument('--max-frames',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/aisle_runs')
    args=parser.parse_args()
    if not args.source.is_file() or not args.model.is_file():parser.error('Source and weights must exist')
    if not 0<args.conf<1:parser.error('Confidence must be between 0 and 1')
    if args.imgsz<=0:parser.error('Image size must be positive')
    product_conf=args.conf if args.product_conf is None else args.product_conf
    if not 0<product_conf<1 or not 0<args.product_iou<=1:parser.error('Invalid product confidence or IoU')
    if args.max_frames is not None and args.max_frames<=0:parser.error('Frame limit must be positive')
    torch.set_num_threads(4)
    people=YOLO(str(ROOT/'yolo11n.pt'));products=YOLO(str(args.model.resolve()))
    if products.names!={0:'product'}:raise ValueError('Expected one product class')
    person_ids=[i for i,n in people.names.items() if n=='person']
    if not person_ids:raise ValueError('Person model lacks person class')
    cap=cv2.VideoCapture(str(args.source));writer=None;total=0;counts=Counter();started=time.perf_counter()
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0:raise ValueError('Unreadable video or FPS')
        ok,frame=cap.read()
        if not ok or frame.shape[:2]!=(680,920):raise ValueError('Pilot ROI requires 920x680 MERL video')
        run=args.output/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
        writer=cv2.VideoWriter(str(run/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(920,680))
        if not writer.isOpened():raise OSError('Cannot open video writer')
        with (run/'detections.csv').open('w',newline='') as handle:
            csvwriter=csv.writer(handle);csvwriter.writerow(['frame','time_seconds','class','track_id','confidence','x1','y1','x2','y2'])
            while ok:
                if frame.shape[:2]!=(680,920):raise ValueError('Video dimensions changed')
                person_result=people.track(frame,persist=True,classes=person_ids,conf=args.conf,imgsz=640,device='cpu',verbose=False)[0]
                product_result=products.track(frame[330:680,:],persist=True,conf=product_conf,iou=args.product_iou,imgsz=args.imgsz,device='cpu',verbose=False)[0]
                annotated=frame.copy()
                for kind,result,dy,color in [('person',person_result,0,(255,170,40)),('product',product_result,330,(40,255,70))]:
                    for box in result.boxes:
                        x1,y1,x2,y2=box.xyxy[0].tolist();y1+=dy;y2+=dy
                        identifier=int(box.id.item()) if box.id is not None else ''
                        confidence=float(box.conf.item());counts[kind]+=1
                        csvwriter.writerow([total,round(total/fps,4),kind,identifier,round(confidence,6),x1,y1,x2,y2])
                        cv2.rectangle(annotated,(round(x1),round(y1)),(round(x2),round(y2)),color,2)
                        text=f'{kind} {identifier} {confidence:.2f}'
                        cv2.putText(annotated,text,(round(x1),max(45,round(y1)-6)),0,.5,color,1)
                cv2.line(annotated,(0,330),(919,330),(0,220,255),1)
                cv2.putText(annotated,'AISLE PRODUCT PILOT | shelf area excluded | no action recognition',(12,25),0,.55,(0,220,255),2)
                writer.write(annotated);total+=1
                if total%500==0:print(f'Processed {total}/{expected}',flush=True)
                if args.max_frames and total>=args.max_frames:break
                ok,frame=cap.read()
        if args.max_frames is None and total!=expected:raise ValueError(f'Decode ended at {total}/{expected}')
        summary=dict(source=str(args.source.resolve()),product_model=str(args.model.resolve()),person_model=str(ROOT/'yolo11n.pt'),product_roi_xyxy=[0,330,920,680],product_imgsz=args.imgsz,confidence=args.conf,product_confidence=product_conf,product_nms_iou=args.product_iou,frames_processed=total,source_frames=expected,fps=fps,detections_by_class=dict(counts),elapsed_seconds=round(time.perf_counter()-started,2),track_id_scope='Separate namespaces for person and product; no association inferred',annotation_quality='Provisional Codex visual labels; human audit pending',action_recognition='not implemented')
        (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(f'Saved {run}',flush=True)
    finally:
        cap.release()
        if writer is not None:writer.release()

if __name__=='__main__':main()
