"""Choose confidence and duplicate suppression using validation frames only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from products import ROOT, validate
from evaluate_aisle_products import iou


def suppress(boxes, scores, confidence, overlap):
    keep=[]
    for index in np.argsort(-np.asarray(scores), kind='stable'):
        if scores[index]<confidence:
            continue
        if all(iou(np.asarray(boxes[index]),np.asarray(boxes[other]))<=overlap for other in keep):
            keep.append(int(index))
    return keep


def measure(frames, confidence, overlap):
    tp=fp=fn=0
    for frame in frames:
        selected=suppress(frame['boxes'],frame['scores'],confidence,overlap)
        matched=set()
        for index in selected:
            candidates=[(iou(np.asarray(frame['boxes'][index]),np.asarray(target)),j)
                        for j,target in enumerate(frame['targets']) if j not in matched]
            score,j=max(candidates,default=(0,-1))
            if score>=.5:matched.add(j)
        tp+=len(matched);fp+=len(selected)-len(matched);fn+=len(frame['targets'])-len(matched)
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    return dict(confidence=confidence,nms_iou=overlap,tp=tp,fp=fp,fn=fn,
                precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'outputs/training/aisle_products_960/weights/best.pt')
    p.add_argument('--dataset',type=Path,default=ROOT/'data/retail/aisle_products_pilot')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/calibration/aisle_products/validation.json')
    args=p.parse_args();validate(args.dataset);torch.set_num_threads(4)
    model=YOLO(str(args.model.resolve()))
    if model.names!={0:'product'}:raise ValueError('Expected product-only weights')
    rows=[r for r in json.loads((args.dataset/'frames.json').read_text()) if r['split']=='val']
    frames=[]
    for row in rows:
        result=model.predict(str(args.dataset/row['image']),conf=.05,iou=.99,max_det=1000,imgsz=960,device='cpu',verbose=False)[0]
        targets=[]
        for x,y,w,h in row['boxes']:
            targets.append([(x-w/2)*row['width'],(y-h/2)*row['height'],(x+w/2)*row['width'],(y+h/2)*row['height']])
        frames.append(dict(image=row['image'],boxes=result.boxes.xyxy.cpu().numpy().tolist(),scores=result.boxes.conf.cpu().numpy().tolist(),targets=targets))
    candidates=[measure(frames,c,n) for c in (.1,.15,.2,.25,.3,.4,.5) for n in (.25,.35,.45,.55,.65,.7)]
    selected=max(candidates,key=lambda r:(r['f1'],r['recall'],r['precision'],r['confidence'],r['nms_iou']))
    baseline=measure(frames,.25,.7)
    # Verify the chosen setting through actual inference, not only the cached sweep.
    verified=[]
    for row in rows:
        result=model.predict(str(args.dataset/row['image']),conf=selected['confidence'],iou=selected['nms_iou'],max_det=1000,imgsz=960,device='cpu',verbose=False)[0]
        original=next(f for f in frames if f['image']==row['image'])
        verified.append(dict(boxes=result.boxes.xyxy.cpu().numpy().tolist(),scores=result.boxes.conf.cpu().numpy().tolist(),targets=original['targets']))
    actual=measure(verified,selected['confidence'],1.0)
    if any(actual[k]!=selected[k] for k in ('tp','fp','fn')):raise ValueError('Cached sweep differs from actual inference')
    report=dict(model=str(args.model.resolve()),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),dataset=str(args.dataset.resolve()),selection_split='val',images=len(rows),selection_rule='Maximum validation F1 at match IoU 0.5; ties prefer recall, precision, confidence, NMS IoU',imgsz=960,baseline=baseline,selected=selected,candidates=candidates,frames=frames,limitation='Provisional AI labels. No test data used for this sweep; calibration is specific to the aisle ROI and current weights.')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(baseline=baseline,selected=selected,output=str(args.output)),indent=2))

if __name__=='__main__':main()
