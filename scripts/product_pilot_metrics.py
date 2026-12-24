"""Measure held-item recall separately from the much larger shelf population."""
import argparse
import json
from pathlib import Path

import numpy as np
from products import DEFAULT, validate


def match_boxes(predictions, targets, threshold=.5):
    """Greedy one-to-one IoU matching, never credit one prediction twice."""
    if not len(predictions) or not len(targets):
        return set(), set()
    p=np.asarray(predictions,dtype=float)
    t=np.asarray(targets,dtype=float)
    low=np.maximum(p[:,None,:2],t[None,:,:2])
    high=np.minimum(p[:,None,2:],t[None,:,2:])
    intersection=np.maximum(high-low,0).prod(axis=2)
    area_p=np.maximum(p[:,2:]-p[:,:2],0).prod(axis=1)
    area_t=np.maximum(t[:,2:]-t[:,:2],0).prod(axis=1)
    iou=intersection/(area_p[:,None]+area_t[None,:]-intersection+1e-12)
    candidates=np.argwhere(iou>=threshold)
    used_p,used_t=set(),set()
    for pi,ti in sorted(candidates.tolist(),key=lambda pair:iou[tuple(pair)],reverse=True):
        if pi not in used_p and ti not in used_t:
            used_p.add(pi);used_t.add(ti)
    return used_p,used_t


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=DEFAULT)
    parser.add_argument('--split',choices=['val','test'],default='test')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--person-model',type=Path,help='Evaluate refinement around detected people')
    parser.add_argument('--person-tiles',action='store_true')
    args=parser.parse_args()
    if args.person_tiles and not args.person_model:
        parser.error('--person-tiles requires --person-model')
    validate(args.dataset)
    records=json.loads((args.dataset/'frames.json').read_text())
    audit=json.loads((args.dataset/'annotation_audit.json').read_text())
    selected=[(r,a) for r,a in zip(records,audit) if r['split']==args.split]
    if len(records)!=len(audit) or any(r['image']!=a['image'] or len(r['boxes'])!=a['shelf_boxes']+a['held_boxes'] for r,a in zip(records,audit)):
        raise ValueError('Annotation audit no longer matches labels; update it before subgroup evaluation')
    from ultralytics import YOLO
    model=YOLO(str(args.model))
    if model.names!={0:'product'}:
        raise ValueError('Use trained product-only weights')
    person_model=YOLO(str(args.person_model)) if args.person_model else None
    def predict(row):
        if person_model:
            import cv2
            from product_inference import predict_with_person_crops
            frame=cv2.imread(str(args.dataset/row['image']))
            classes=[k for k,v in person_model.names.items() if v=='person']
            if not classes:raise ValueError('The separate model must have a person class')
            people=person_model.predict(frame,classes=classes,conf=.25,imgsz=640,
                                       device='cpu',verbose=False)[0].boxes.xyxy.cpu().numpy()
            return predict_with_person_crops(model,frame,people,tiled=args.person_tiles)
        return model.predict(source=str(args.dataset/row['image']),
                             imgsz=960,device='cpu',conf=.25,iou=.7,verbose=False)[0]
    predictions=(predict(r) for r,_ in selected)
    stats={name:dict(targets=0,matched=0) for name in ('shelf','held')}
    details=[];false_positives=0
    for (row,entry),result in zip(selected,predictions):
        targets=[]
        for x,y,w,h in row['boxes']:
            targets.append([(x-w/2)*row['width'],(y-h/2)*row['height'],
                            (x+w/2)*row['width'],(y+h/2)*row['height']])
        boxes=result.boxes.xyxy.cpu().numpy()
        used_p,used_t=match_boxes(boxes,targets)
        boundary=entry['shelf_boxes']
        held_matched=sum(t>=boundary for t in used_t)
        stats['shelf']['targets']+=boundary
        stats['shelf']['matched']+=len(used_t)-held_matched
        stats['held']['targets']+=entry['held_boxes']
        stats['held']['matched']+=held_matched
        false_positives+=len(boxes)-len(used_p)
        details.append(dict(image=row['image'],held_targets=entry['held_boxes'],
                            held_matched=held_matched,predictions=len(boxes)))
    for entry in stats.values():
        entry['recall']=entry['matched']/entry['targets'] if entry['targets'] else None
    report=dict(split=args.split,model=str(args.model.resolve()),confidence=.25,
                match_iou=.5,nms_iou=.5 if person_model else .7,groups=stats,
                person_crop_refinement=bool(person_model),
                person_tiles=args.person_tiles,
                unmatched_predictions=false_positives,frames=details,
                limitation='AI-assisted pilot labels; one fixed camera and repeated shelf stock. Not independent ground truth or evidence of generalization to other stores.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2))


if __name__=='__main__':main()
