"""Isolate model and search-window changes at the same 50 development moments."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from run_real_store_videos import merge
from report_real_store_video_run import score,total_scores
ROOT=Path(__file__).resolve().parents[1]


def main():
    labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text())
    models={'baseline':ROOT/'outputs/experiments/real_held_products_45d48dfc/training/weights/last.pt','candidate':ROOT/'outputs/experiments/real_held_products_corrections_v3/training/weights/last.pt'}
    runs={'baseline':ROOT/'outputs/real_store_video_runs/run_f6dc8e98','candidate':ROOT/'outputs/real_store_video_runs/run_921a86c5'}
    requested=defaultdict(dict)
    for r in labels:requested[r['source']][r['frame']]=r
    windows={kind:defaultdict(list) for kind in runs}
    for kind,run in runs.items():
        for src,wanted in requested.items():
            with (run/Path(src).stem/'crop_proposals.csv').open(newline='') as f:
                for row in csv.DictReader(f):
                    frame=int(row['frame'])
                    if frame in wanted:windows[kind][(src,frame)].append([int(row[k]) for k in ('x1','y1','x2','y2')])
    raw={}
    for src,wanted in requested.items():
        cap=cv2.VideoCapture(str(ROOT/src));i=0
        while True:
            ok,im=cap.read()
            if not ok:break
            if i in wanted:raw[(src,i)]=im
            i+=1
            if i>max(wanted):break
        cap.release()
    torch.set_num_threads(4);results={}
    for model_name,path in models.items():
        model=YOLO(str(path))
        for window_name in runs:
            scored=[]
            for r in labels:
                key=(r['source'],r['frame']);im=raw[key];bounds=windows[window_name][key];data=[]
                if bounds:
                    crops=[im[b:d,a:c] for a,b,c,d in bounds]
                    preds=model.predict(crops,conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
                    for (a,b,c,d),prediction in zip(bounds,preds):
                        batch=prediction.boxes.data.cpu().numpy().copy();batch[:,[0,2]]+=a;batch[:,[1,3]]+=b;data.extend(batch.tolist())
                merged=merge(data);a,b,c,d=r['crop_xyxy'];local=[]
                for x1,y1,x2,y2,confidence,_ in merged:
                    if a<=(x1+x2)/2<c and b<=(y1+y2)/2<d:local.append(([max(0,float(x1-a)),max(0,float(y1-b)),min(480,float(x2-a)),min(480,float(y2-b))],float(confidence)))
                gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
                scored.append(dict(index=r['index'],counts=score(gt,local)))
            summary=total_scores(scored,'counts');results[f'{model_name}_model__{window_name}_windows']=dict(summary=summary,rows=scored)
            print(model_name,window_name,summary,flush=True)
    result=dict(scope='Same 50 AI-labeled training moments, not independent evaluation. Actual sequentially decoded source frames and stored window proposals are reused. No tracker influence on raw product predictions.',confidence=.25,nms_iou=.5,matching_iou=.5,independent_evaluation=False,results=results)
    out=ROOT/'outputs/real_product_corrections_result';out.mkdir(exist_ok=True);(out/'ablation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
