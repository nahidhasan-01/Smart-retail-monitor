"""Merge full-frame product predictions with larger views around people."""
import cv2
import numpy as np


def merge_boxes(boxes, confidence=.25, iou=.5):
    data=np.asarray(boxes,dtype=np.float32).reshape(-1,6)
    if not len(data):return data
    xywh=data[:,:4].copy();xywh[:,2:]-=xywh[:,:2]
    keep=cv2.dnn.NMSBoxes(xywh.tolist(),data[:,4].tolist(),confidence,iou)
    indices=np.asarray(keep,dtype=int).reshape(-1)
    return data[indices]


def crop_windows(left,top,right,bottom,tiled=False):
    if not tiled:return [(left,top,right,bottom)]
    def positions(start,end):
        last=max(start,end-256)
        return sorted(set(list(range(start,last+1,192))+[last]))
    return [(x,y,min(x+256,right),min(y+256,bottom))
            for y in positions(top,bottom) for x in positions(left,right)]


def predict_with_person_crops(model,frame,people,confidence=.25,imgsz=960,padding=80,tiled=False):
    """Refine small products without inferring ownership or placement events."""
    if model.names!={0:'product'}:
        raise ValueError('Person crops require a product-only model')
    height,width=frame.shape[:2]
    results=model.predict(frame,conf=confidence,imgsz=imgsz,device='cpu',verbose=False)[0]
    boxes=results.boxes.data.cpu().numpy().tolist()
    for x1,y1,x2,y2 in people:
        left,top=max(0,int(x1)-padding),max(0,int(y1)-padding)
        right,bottom=min(width,int(x2)+padding),min(height,int(y2)+padding)
        if right<=left or bottom<=top:continue
        for a,b,c,d in crop_windows(left,top,right,bottom,tiled):
            prediction=model.predict(frame[b:d,a:c],conf=confidence,
                                     imgsz=640,device='cpu',verbose=False)[0]
            data=prediction.boxes.data.cpu().numpy().copy()
            if tiled:
                # Overlap provides another complete view; reject cut-off edge
                # proposals that would duplicate fragments of a full product.
                complete=(data[:,0]>2)&(data[:,1]>2)&(data[:,2]<c-a-2)&(data[:,3]<d-b-2)
                data=data[complete]
            data[:,[0,2]]+=a;data[:,[1,3]]+=b
            boxes.extend(data.tolist())
    from ultralytics.engine.results import Results
    import torch
    return Results(orig_img=frame,path=results.path,names=results.names,
                   boxes=torch.from_numpy(merge_boxes(boxes,confidence)))
