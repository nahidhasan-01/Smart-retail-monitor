"""Render actual candidate observations with readable product/bag labels."""
import json
from pathlib import Path
import threading

import cv2
import numpy as np

from placement_events_v1 import center
from run_real_store_videos import sha
from upload_video_inference import encode_annotated_video

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/test_1000058582_20261111'
CANDIDATE=ROOT/'outputs/bag_placement_candidate_v3/rescue_tracked'
OUT=ROOT/'outputs/bag_placement_review_v3'


def label(image,text,box,color,position='top'):
    a,b,c,d=np.round(box).astype(int)
    cv2.rectangle(image,(a,b),(c,d),color,2)
    font=.56;(width,height),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,font,1)
    x,y=(c+9,d-4) if position=='bag' else (c+9,max(110,b+height)) if position=='product' else (a,max(110,b-8))
    x=max(4,min(image.shape[1]-width-12,x));y=max(110,min(image.shape[0]-42,y))
    cv2.rectangle(image,(x-4,y-height-7),(x+width+6,y+5),(12,17,22),-1)
    cv2.putText(image,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,font,color,1,cv2.LINE_AA)
    if position in ['bag','product']:cv2.line(image,(c,round((b+d)/2)),(x-4,y-5),color,1,cv2.LINE_AA)


def near_hand(track,people):
    point=center(track['box'])
    return any(np.hypot(point[0]-wrist[0],point[1]-wrist[1])<=(person['box'][3]-person['box'][1])*.15
               for person in people for wrist in person.get('wrists',{}).values() if wrist[2]>=.55)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'annotated.mp4').exists():raise ValueError('Preserve completed rendering')
    base=json.loads((BASE/'detections.json').read_text());observations=json.loads((CANDIDATE/'observations.json').read_text())
    candidate=json.loads((CANDIDATE/'candidate.json').read_text());events=json.loads((CANDIDATE/'events.json').read_text());summary=json.loads((BASE/'summary.json').read_text())
    assert sha(BASE/'source.mp4')==summary['normalized_sha256'] and observations['source_sha256']==candidate['source_sha256']==base['source_sha256']
    assert len(observations['frames'])==base['total_frames']==240
    cap=cv2.VideoCapture(str(BASE/'source.mp4'));intermediate=OUT/'render-intermediate.mp4'
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),base['fps'],(base['width'],base['height']));assert writer.isOpened()
    last_pose=[];display_counts={'products':0,'bags':0}
    try:
        for index,(row,old) in enumerate(zip(observations['frames'],base['frames'])):
            ok,image=cap.read();assert ok
            if old['pose_people']:last_pose=old['pose_people']
            for person in [d for d in old['detections'] if d['class']=='person']:
                label(image,f"Person #{person['track_id']}",person['box'],(255,175,80))
            for basket in [d for d in old['detections'] if d['class']=='shopping_basket']:
                label(image,'Shopping basket',basket['box'],(60,200,255))
            for bag in row['bags']:
                text=f"Personal bag {bag['detector_confidence']:.0%}" if bag['observation_kind']=='detector' else 'Personal bag / image track'
                label(image,text,bag['box'],(225,135,235),'bag');display_counts['bags']+=1
            for product in row['products']:
                if not near_hand(product,last_pose):continue
                text=f"Product {product['detector_confidence']:.0%}" if product['observation_kind']=='detector' else 'Product / image track'
                label(image,text,product['box'],(95,255,150),'product');display_counts['products']+=1
            cv2.rectangle(image,(0,0),(base['width'],40),(12,17,22),-1)
            cv2.putText(image,'SIGMOIX AI / DEVELOPMENT DEMO / EXPERIMENTAL REVIEW',(12,27),0,.58,(180,245,160),1,cv2.LINE_AA)
            if any(event['end_frame']<=index<=event['end_frame']+round(2*base['fps']) for event in events['events']):
                cv2.rectangle(image,(0,44),(base['width'],93),(35,35,185),-1)
                cv2.putText(image,'REVIEW ALERT: Possible product placement into personal bag',(14,76),0,.72,(255,255,255),2,cv2.LINE_AA)
            cv2.rectangle(image,(0,base['height']-28),(base['width'],base['height']),(12,17,22),-1)
            cv2.putText(image,f'{index/base["fps"]:05.2f}s   |   Model scores are not accuracy. Image tracks stop when visual support is lost.',(12,base['height']-9),0,.44,(220,225,225),1,cv2.LINE_AA)
            writer.write(image)
    finally:cap.release();writer.release()
    encode_annotated_video(intermediate,BASE/'source.mp4',OUT/'annotated.mp4',summary['video'],OUT/'encoding.log',threading.Event())
    derived=dict(candidate,annotated_sha256=sha(OUT/'annotated.mp4'),display_counts=display_counts,
                 product_rendering='Only tracks near a currently observed hand; no manual boxes or event times.',
                 training_clip_consumed=True)
    (OUT/'candidate.json').write_text(json.dumps(derived,indent=2)+'\n');(OUT/'events.json').write_text(json.dumps(events,indent=2)+'\n')
    inputs=[Path(__file__),CANDIDATE/'plan.json',CANDIDATE/'candidate.json',CANDIDATE/'observations.json',CANDIDATE/'events.json',BASE/'source.mp4',BASE/'detections.json']
    (OUT/'render-provenance.json').write_text(json.dumps(dict(input_hashes={str(path.relative_to(ROOT)):sha(path) for path in inputs},
          model_outputs_unmodified=True,event_times_unmodified=True,labels_offset_for_readability=True,manual_event_times=False,manual_boxes=False,independent_accuracy=False),indent=2)+'\n')
    print(json.dumps(dict(display_counts=display_counts,event_times=[event['time_seconds'] for event in events['events']]),indent=2))


if __name__=='__main__':main()
