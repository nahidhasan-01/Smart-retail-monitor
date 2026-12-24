"""Verify all rendered frames, detection bounds and frozen experiment hashes."""
import csv
import hashlib
import json
import math
from collections import Counter
import cv2
from products import ROOT


def main():
    root=ROOT/'outputs/aisle_v5_holdout'
    runs=sorted((root/'video').glob('*/summary.json'));assert runs
    run=runs[-1].parent;summary=json.loads(runs[-1].read_text())
    selection=json.loads((root/'frozen_selection.json').read_text())
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(ROOT/'outputs/models/aisle_products_v5_selected.pt')==selection['model_sha256']
    assert summary['product_confidence']==selection['confidence']
    assert summary['product_nms_iou']==selection['nms_iou']
    assert summary['product_imgsz']==selection['imgsz']
    assert summary['frames_processed']==summary['source_frames']==4093
    cap=cv2.VideoCapture(str(run/'annotated.mp4'));assert cap.isOpened()
    assert cap.get(cv2.CAP_PROP_FPS)==summary['fps']==30
    count=0;samples=[]
    while True:
        ok,image=cap.read()
        if not ok:break
        assert image.shape[:2]==(680,920)
        if count in [0,1320,3300,4092]:samples.append(image);cv2.imwrite(str(root/f'video_frame_{count:04}.jpg'),image)
        count+=1
    cap.release();assert count==4093
    preview=cv2.vconcat([cv2.hconcat([cv2.resize(im,(460,340)) for im in samples[:2]]),cv2.hconcat([cv2.resize(im,(460,340)) for im in samples[2:]])])
    cv2.imwrite(str(root/'video_preview.jpg'),preview)
    counts=Counter()
    with (run/'detections.csv').open() as file:
        for r in csv.DictReader(file):
            frame=int(r['frame']);timestamp=float(r['time_seconds']);confidence=float(r['confidence'])
            x1,y1,x2,y2=[float(r[k]) for k in ['x1','y1','x2','y2']]
            assert all(math.isfinite(x) for x in [timestamp,confidence,x1,y1,x2,y2])
            assert 0<=frame<4093 and abs(timestamp-frame/30)<.0001 and 0<=confidence<=1
            assert 0<=x1<=x2<=920 and 0<=y1<=y2<=680
            assert r['class'] in ['person','product']
            if r['class']=='product':assert y1>=330
            counts[r['class']]+=1
    assert dict(counts)==summary['detections_by_class']
    lock=json.loads((root/'annotation_lock.json').read_text())
    assert h(root/'annotations.json')==lock['annotation_sha256']==selection['annotation_sha256']
    for filename,digest in lock['sample_sha256'].items():assert h(root/filename)==digest
    dataset_locks=json.loads((ROOT/'outputs/aisle_v5_review/dataset_lock.json').read_text())
    for filename,digest in dataset_locks.items():assert h(ROOT/filename)==digest,filename
    result=dict(video=str((run/'annotated.mp4').relative_to(ROOT)),source=summary['source'],frames_decoded=count,fps=30,dimensions=[920,680],sample_frames=[0,1320,3300,4092],detections_by_class=dict(counts),model_sha256=selection['model_sha256'],coordinate_bounds='all CSV rows checked; products y>=330',annotation_lock='unchanged after evaluation',dataset_lock='unchanged after training',status='passed')
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
