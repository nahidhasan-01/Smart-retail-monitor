"""Evaluate fixed product model on held-out aisle crops; save machine-readable results."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from products import ROOT,validate


def iou(a,b):
    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:]);inter=np.prod(np.maximum(0,hi-lo))
    return float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter+1e-12))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--imgsz',type=int,default=960);p.add_argument('--name',default='aisle_products_960_test')
    p.add_argument('--dataset',type=Path,default=ROOT/'data/retail/aisle_products_pilot')
    p.add_argument('--conf',type=float,default=.25);p.add_argument('--nms-iou',type=float,default=.7)
    args=p.parse_args()
    if args.imgsz<=0:p.error('Image size must be positive')
    if not 0<args.conf<1 or not 0<args.nms_iou<=1:p.error('Invalid confidence or NMS IoU')
    root=args.dataset.resolve();validate(root);torch.set_num_threads(4)
    model=YOLO(str(args.model.resolve()))
    if model.names!={0:'product'}:raise ValueError('Expected trained product-only weights')
    metrics=model.val(data=str(root/'data.yaml'),split='test',device='cpu',imgsz=args.imgsz,iou=args.nms_iou,batch=4,workers=0,plots=True,project=str(ROOT/'outputs/evaluation'),name=args.name)
    rows=[r for r in json.loads((root/'frames.json').read_text()) if r['split']=='test']
    tp=fp=fn=0;negatives_with_fp=0;details=[]
    for r in rows:
        prediction=model.predict(str(root/r['image']),conf=args.conf,iou=args.nms_iou,imgsz=args.imgsz,device='cpu',verbose=False)[0]
        pred=prediction.boxes.xyxy.cpu().numpy();scores=prediction.boxes.conf.cpu().numpy()
        gt=[]
        for x,y,w,h in r['boxes']:gt.append(np.array([(x-w/2)*r['width'],(y-h/2)*r['height'],(x+w/2)*r['width'],(y+h/2)*r['height']]))
        matched=set();hits=0
        for idx in np.argsort(-scores):
            candidates=[(iou(pred[idx],g),j) for j,g in enumerate(gt) if j not in matched]
            overlap,j=max(candidates,default=(0,-1))
            if overlap>=.5:matched.add(j);hits+=1
        misses=len(gt)-hits;extras=len(pred)-hits;tp+=hits;fp+=extras;fn+=misses
        negatives_with_fp+=not gt and extras>0
        details.append(dict(image=r['image'],true_positive=hits,false_positive=extras,false_negative=misses,predicted_boxes=pred.tolist(),confidence=scores.tolist()))
    report=dict(model=str(args.model.resolve()),dataset=str(root),imgsz=args.imgsz,nms_iou=args.nms_iou,scope='Aisle crops [0,330,920,680] only; no shelf accuracy measurement',annotation_quality='Provisional Codex visual annotations; human audit pending',test_images=len(rows),ultralytics_metrics={k:float(v) for k,v in metrics.results_dict.items()},fixed_threshold=dict(confidence=args.conf,iou=.5,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,negative_images_with_false_positive=negatives_with_fp),frames=details)
    output=Path(metrics.save_dir)/'evaluation.json';output.write_text(json.dumps(report,indent=2)+'\n');print(f'Wrote {output}',flush=True)

if __name__=='__main__':main()
