"""Preserve current product boxes and admit only strong, separate rescue proposals."""
from placement_events_v1 import center,inside,iou
from product_nested_duplicates_v1 import suppress_nested_duplicates
from run_real_store_videos import merge

RESCUE_MIN_CONFIDENCE=.65
DUPLICATE_IOU=.15


def fuse(primary,supplemental):
    result=[dict(row,prediction_origin='current_detector') for row in primary]
    for row in sorted(supplemental,key=lambda item:item['confidence'],reverse=True):
        if row['confidence']<RESCUE_MIN_CONFIDENCE:continue
        if any(iou(row['box'],old['box'])>DUPLICATE_IOU or inside(center(row['box']),old['box']) or inside(center(old['box']),row['box']) for old in result):continue
        result.append(dict(row,prediction_origin='rescue_detector'))
    return result


def infer_one(model,image,windows):
    if not windows:return []
    predictions=model.predict([image[b:d,a:c] for a,b,c,d in windows],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
    proposals=[]
    for (a,b,c,d),prediction in zip(windows,predictions):
        boxes=suppress_nested_duplicates(prediction.boxes.data.cpu().numpy()).copy()
        boxes[:,[0,2]]+=a;boxes[:,[1,3]]+=b;proposals.extend(boxes.tolist())
    return [dict(box=[float(v) for v in row[:4]],confidence=float(row[4])) for row in merge(proposals,conf=.25,iou=.5)]


def infer(primary_model,rescue_model,image,windows):
    return fuse(infer_one(primary_model,image,windows),infer_one(rescue_model,image,windows))
