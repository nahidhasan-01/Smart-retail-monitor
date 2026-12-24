"""Replay actual candidate bag inference against cached, fingerprinted pipeline output."""
import argparse
import json
import threading
from pathlib import Path

import cv2
from ultralytics import YOLO

from prepare_personal_bags_v1 import ROOT, sha
from placement_events_v1 import PlacementReviewer, iou
from upload_video_inference import encode_annotated_video


def draw(frame, detections, bags):
    colors={'person':(255,175,70),'held_product':(130,245,170),'shopping_basket':(220,120,245),'personal_bag':(60,185,255)}
    for row in detections+bags:
        a,b,c,d=map(round,row['box']);color=colors[row['class']]
        cv2.rectangle(frame,(a,b),(c,d),color,2)
        label={'person':'Person','held_product':'Product','shopping_basket':'Basket','personal_bag':'Bag'}[row['class']]
        cv2.putText(frame,f"{label} {row['confidence']:.0%}",(a,max(18,b-6)),0,.58,color,2,cv2.LINE_AA)
    return frame


def render(name,model,checkpoint,output):
    source_folder=ROOT/'outputs/placement_validation_v2'/name
    summary=json.loads((source_folder/'summary.json').read_text());source=source_folder/'source.mp4'
    if sha(source)!=summary['normalized_sha256'] or sha(source_folder/'detections.json')!=summary['detections_sha256']:
        raise ValueError('Cached source/detection alignment is not verified')
    detections=json.loads((source_folder/'detections.json').read_text())
    cap=cv2.VideoCapture(str(source));fps=cap.get(5);total=int(cap.get(7))
    intermediate=output/(name+'-intermediate.mp4');target=output/(name+'-comparison.mp4')
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,440))
    if not writer.isOpened():raise ValueError('Video writer unavailable')
    reviewer=PlacementReviewer(detections['width'],detections['height'],fps)
    baseline_bags=[];candidate_bags=[];observations=[];suppressed=0;frames=0
    try:
        while True:
            ok,raw=cap.read()
            if not ok:break
            row=detections['frames'][frames];assert row['frame']==frames
            objects=[d for d in row['detections'] if d['class']!='personal_bag']
            if frames%3==0:
                baseline_bags=[d for d in row['detections'] if d['class']=='personal_bag']
                prediction=model.predict(raw,classes=[24,26,28],conf=.4,iou=.7,imgsz=640,device='cpu',verbose=False)[0]
                candidate_bags=[]
                for box in prediction.boxes:
                    bag=dict(box=box.xyxy[0].tolist(),confidence=float(box.conf.item()),bag_type=model.names[int(box.cls.item())],track_id=None,**{'class':'personal_bag'})
                    if any(iou(bag['box'],b['box'])>.25 for b in objects if b['class']=='shopping_basket'):
                        suppressed+=1;continue
                    candidate_bags.append(bag)
                reviewer.step(frames,row['pose_people'],[d for d in objects if d['class']=='held_product'],candidate_bags,[d for d in objects if d['class']=='shopping_basket'])
                observations.append(dict(frame=frames,time_seconds=frames/fps,baseline_bags=baseline_bags,candidate_bags=candidate_bags))
            left=draw(raw.copy(),objects,baseline_bags);right=draw(raw.copy(),objects,candidate_bags)
            left=cv2.resize(left,(640,360));right=cv2.resize(right,(640,360))
            import numpy as np
            canvas=np.full((440,1280,3),(16,21,15),dtype=np.uint8);canvas[45:405,:640]=left;canvas[45:405,640:]=right
            cv2.putText(canvas,'CURRENT COCO BAG DETECTOR',(15,29),0,.65,(220,235,215),1,cv2.LINE_AA)
            cv2.putText(canvas,'V2 CANDIDATE / NOT DEPLOYED',(655,29),0,.65,(80,210,255),1,cv2.LINE_AA)
            cv2.putText(canvas,f'{name} {frames/fps:.2f}s | Related development footage; includes training moments | 8 Hz bag boxes held for display',(12,428),0,.48,(205,220,195),1,cv2.LINE_AA)
            writer.write(canvas);frames+=1
    finally:cap.release();writer.release()
    if frames!=total:raise ValueError('Source decode is incomplete')
    encode_annotated_video(intermediate,source,target,dict(frames=frames,fps=fps),output/(name+'-encoding.log'),threading.Event())
    capture=cv2.VideoCapture(str(target));decoded=0
    while True:
        ok,image=capture.read()
        if not ok:break
        if image.shape[:2]!=(440,1280):raise ValueError('Unexpected output dimensions')
        decoded+=1
    capture.release()
    if decoded!=frames:raise ValueError('Comparison output is incomplete')
    (output/(name+'-observations.json')).write_text(json.dumps(dict(source_sha256=summary['source_sha256'],normalized_sha256=summary['normalized_sha256'],
        cached_detections_sha256=summary['detections_sha256'],candidate=checkpoint,observations=observations,
        events=reviewer.events,assessment=reviewer.report(),basket_conflicts_suppressed=suppressed,
        independent_accuracy=False,event_accuracy=None,operational_alerts_validated=False,
        display_note='Bag boxes held between sampled frames only for display; reviewer receives fresh observations at 8 Hz.'),indent=2)+'\n')
    intermediate.unlink()
    return dict(clip=name,output=str(target.relative_to(ROOT)),sha256=sha(target),frames=frames,decoded_frames=decoded,
                source_sha256=summary['source_sha256'],normalized_sha256=summary['normalized_sha256'],candidate_sha256=checkpoint['sha256'],
                bag_observations=sum(len(r['candidate_bags']) for r in observations),baseline_bag_observations=sum(len(r['baseline_bags']) for r in observations),
                event_proposals=len(reviewer.events),independent_accuracy=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--trial',default='v2',choices=['v1','v2']);args=parser.parse_args()
    experiment=ROOT/f'outputs/experiments/personal_bags_{args.trial}';output=ROOT/f'outputs/personal_bags_{args.trial}'
    checkpoint=json.loads((experiment/'checkpoint.json').read_text());weight=ROOT/checkpoint['path']
    if sha(weight)!=checkpoint['sha256']:raise ValueError('Candidate checkpoint changed')
    model=YOLO(str(weight));results=[]
    for name in ['IMG_1470','IMG_1471']:
        if (output/(name+'-comparison.mp4')).exists():raise ValueError('Refusing to overwrite comparison evidence')
        results.append(render(name,model,checkpoint,output));print('Verified',name,results[-1]['decoded_frames'],'frames',flush=True)
    (output/'video_verification.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
