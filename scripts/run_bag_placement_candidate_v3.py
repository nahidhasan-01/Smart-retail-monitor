"""Replay frozen current-model video observations with image-supported bag review.

This is an experimental local candidate. Cached person/product/basket/pose outputs
are fingerprinted; bag crop inference and appearance tracking run on actual pixels.
No timestamps, bag regions or product boxes are supplied by a manual annotation.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from bag_placement_review_v3 import BagPlacementReviewer, BagReviewPolicy, basket_conflict
from product_appearance_tracks import AppearanceTracks, FlowPolicy
from placement_events_v1 import iou,center,inside
from run_real_store_videos import sha,merge
from run_real_store_videos import crop_windows
from product_nested_duplicates_v1 import suppress_nested_duplicates
from product_rescue_v3 import fuse,RESCUE_MIN_CONFIDENCE,DUPLICATE_IOU
from upload_video_inference import encode_annotated_video

ROOT=Path(__file__).resolve().parents[1]


def bag_windows(people,width,height):
    windows=set()
    for person in people:
        a,b,c,d=person['box'];height_person=d-b
        for fraction in [0.,.35]:
            window=(max(0,round(a-height_person*.12)),max(0,round(b+height_person*fraction)),
                    min(width,round(c+height_person*.12)),min(height,round(d)))
            if min(window[2]-window[0],window[3]-window[1])>=32:windows.add(window)
    return sorted(windows)


def bag_proposals(model,image,people,baskets):
    height,width=image.shape[:2];windows=bag_windows(people,width,height);proposals=[]
    if not windows:return proposals
    results=model.predict([image[b:d,a:c] for a,b,c,d in windows],classes=[24,26,28],conf=.3,imgsz=640,device='cpu',verbose=False)
    for window,result in zip(windows,results):
        a,b,_,_=window
        for box in result.boxes:
            x1,y1,x2,y2=box.xyxy[0].tolist();target=[x1+a,y1+b,x2+a,y2+b]
            if any(basket_conflict(target,basket['box']) for basket in baskets):continue
            # Worn/carried torso-to-knee bag scope; do not reinterpret heads as bags.
            valid=False
            for person in people:
                px1,py1,px2,py2=person['box'];ph=py2-py1;cx,cy=center(target)
                if py1+.32*ph<=cy<=py1+.9*ph and px1-.15*ph<=cx<=px2+.15*ph and .04*ph<=target[3]-target[1]<=.6*ph:valid=True
            if valid:proposals.append([*target,float(box.conf.item()),0])
    return [dict(box=[float(v) for v in row[:4]],confidence=float(row[4])) for row in merge(proposals,conf=.3,iou=.45)]


def draw_box(image,box,color,text):
    a,b,c,d=np.round(box).astype(int);cv2.rectangle(image,(a,b),(c,d),color,2)
    y=max(55,b-7);cv2.rectangle(image,(a,y-17),(min(image.shape[1],a+max(85,len(text)*8)),y+4),(12,17,20),-1)
    cv2.putText(image,text,(a+3,y),cv2.FONT_HERSHEY_SIMPLEX,.46,color,1,cv2.LINE_AA)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True,help='Current-model run folder with normalized source, detections and summary')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--product-weight',type=Path,help='Optional separate experimental product checkpoint for fresh crop inference')
    parser.add_argument('--product-mode',choices=['replacement','rescue'],default='replacement')
    args=parser.parse_args();baseline=args.baseline.resolve();output=args.output.resolve()
    if (output/'candidate.json').exists():raise ValueError('Preserve existing candidate output; choose a new directory')
    output.mkdir(parents=True,exist_ok=True)
    saved=json.loads((baseline/'detections.json').read_text());summary=json.loads((baseline/'summary.json').read_text())
    assert sha(baseline/'source.mp4')==summary['normalized_sha256'] and sha(baseline/'detections.json')==summary['detections_sha256']
    assert saved['source_sha256']==summary['source_sha256'] and saved['model_signature']==summary['model_signature']
    config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text());bag_weight=ROOT/config['weights']['person']['path']
    assert sha(bag_weight)==config['weights']['person']['sha256']
    inputs=[Path(__file__),ROOT/'scripts/product_appearance_tracks.py',ROOT/'scripts/bag_placement_review_v3.py',
            baseline/'detections.json',baseline/'summary.json',baseline/'source.mp4',bag_weight]
    if args.product_weight:inputs.extend([args.product_weight.resolve(),ROOT/'scripts/product_rescue_v3.py'])
    plan=dict(client_date='2026-11-11',baseline=str(baseline.relative_to(ROOT)),source_sha256=saved['source_sha256'],
              inherited_model_signature=saved['model_signature'],input_hashes={str(path.relative_to(ROOT)):sha(path) for path in inputs},
              flow_policy=asdict(FlowPolicy()),event_policy=asdict(BagReviewPolicy()),
              bag_inference=dict(confidence=.3,imgsz=640,classes=[24,26,28],person_crop_margin=.12,top_fractions=[0,.35],
                                 bag_center_height_range=[.32,.9],bag_height_range=[.04,.6],basket_conflict_iou=.25),
              object_predictions='Current frozen detections plus actual fresh YOLO11n bag crops; image-supported continuation is labelled optical_flow.',
              candidate_product_weight=str(args.product_weight) if args.product_weight else None,
              product_mode=args.product_mode,rescue_min_confidence=RESCUE_MIN_CONFIDENCE,rescue_duplicate_iou=DUPLICATE_IOU,
              training_performed=bool(args.product_weight),manual_boxes=False,manual_event_times=False,development_clip_consumed=True,
              deployed=False,independent_accuracy=False)
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    torch.set_num_threads(4);cv2.setNumThreads(2);model=YOLO(str(bag_weight))
    product_model=YOLO(str(args.product_weight)) if args.product_weight else None
    if product_model:assert product_model.names=={0:'held_product'}
    product_tracks=AppearanceTracks(saved['fps']);bag_tracks=AppearanceTracks(saved['fps']);reviewer=BagPlacementReviewer(saved['fps'])
    cap=cv2.VideoCapture(str(baseline/'source.mp4'));intermediate=output/'candidate-intermediate.mp4'
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),saved['fps'],(saved['width'],saved['height']))
    assert writer.isOpened();rows=[];totals=Counter();started=time.monotonic()
    try:
        for index,original in enumerate(saved['frames']):
            ok,image=cap.read();assert ok
            people=[row for row in original['detections'] if row['class']=='person']
            baskets=[row for row in original['detections'] if row['class']=='shopping_basket']
            raw_products=[row for row in original['detections'] if row['class']=='held_product' and row['confidence']>=.45]
            if product_model:
                windows=crop_windows([[*person['box'],person['track_id'] or -1,person['confidence']] for person in people],saved['width'],saved['height'])
                proposals=[]
                if windows:
                    predictions=product_model.predict([image[b:d,a:c] for (a,b,c,d),_ in windows],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
                    for ((a,b,c,d),_),prediction in zip(windows,predictions):
                        boxes=suppress_nested_duplicates(prediction.boxes.data.cpu().numpy()).copy();boxes[:,[0,2]]+=a;boxes[:,[1,3]]+=b;proposals.extend(boxes.tolist())
                fresh=[dict(box=[float(v) for v in box[:4]],confidence=float(box[4])) for box in merge(proposals,conf=.25,iou=.5)]
                if args.product_mode=='rescue':
                    primary=[row for row in original['detections'] if row['class']=='held_product']
                    fresh=fuse(primary,fresh)
                raw_products=[row for row in fresh if row['confidence']>=.45]
            products=product_tracks.step(index,image,raw_products)
            raw_bags=bag_proposals(model,image,people,baskets) if index%3==0 else []
            bags=bag_tracks.step(index,image,raw_bags)
            # A bag flowing onto a basket or head must be discarded on the current frame.
            bags=[bag for bag in bags if not any(basket_conflict(bag['box'],basket['box']) for basket in baskets)]
            new=reviewer.step(index,original['pose_people'],products,bags,baskets) if index%3==0 else []
            counts=Counter({f"product_{kind}":sum(row['observation_kind']==kind for row in products) for kind in ['detector','optical_flow']})
            counts.update({f"bag_{kind}":sum(row['observation_kind']==kind for row in bags) for kind in ['detector','optical_flow']});totals.update(counts)
            rows.append(dict(frame=index,time_seconds=index/saved['fps'],products=products,bags=bags,new_events=[row['id'] for row in new]))
            rendered=image.copy()
            for person in people:draw_box(rendered,person['box'],(255,174,80),f"Person #{person['track_id']}")
            for basket in baskets:draw_box(rendered,basket['box'],(60,190,255),'Basket')
            for row in products:
                text=f"Product {row['detector_confidence']:.0%}" if row['observation_kind']=='detector' else 'Product track / flow'
                draw_box(rendered,row['box'],(80,245,150),text)
            for row in bags:
                text=f"Bag {row['detector_confidence']:.0%}" if row['observation_kind']=='detector' else 'Bag track / flow'
                draw_box(rendered,row['box'],(215,120,230),text)
            cv2.rectangle(rendered,(0,0),(saved['width'],40),(15,20,25),-1)
            cv2.putText(rendered,'SIGMOIX AI / EXPERIMENTAL BAG-PLACEMENT REVIEW',(12,27),0,.58,(200,245,120),1,cv2.LINE_AA)
            active=[event for event in reviewer.events if 0<=index-event['end_frame']<=round(2*saved['fps'])]
            if active:
                cv2.rectangle(rendered,(0,44),(saved['width'],92),(35,35,185),-1)
                cv2.putText(rendered,'REVIEW ALERT: Possible product placement into personal bag',(14,75),0,.72,(255,255,255),2,cv2.LINE_AA)
            writer.write(rendered)
            if index%48==0:print(json.dumps(dict(frame=index,total_frames=saved['total_frames'],events=len(reviewer.events),elapsed_seconds=round(time.monotonic()-started,1))),flush=True)
        assert not cap.read()[0]
    finally:cap.release();writer.release()
    encode_annotated_video(intermediate,baseline/'source.mp4',output/'annotated.mp4',summary['video'],output/'encoding.log',threading.Event())
    checked=cv2.VideoCapture(str(output/'annotated.mp4'));decoded=0
    while True:
        ok,image=checked.read()
        if not ok:break
        assert image.shape[:2]==(saved['height'],saved['width']);decoded+=1
    checked.release();assert decoded==saved['total_frames']
    for path,digest in plan['input_hashes'].items():assert sha(ROOT/path)==digest
    (output/'observations.json').write_text(json.dumps(dict(source_sha256=saved['source_sha256'],frames=rows),separators=(',',':'))+'\n')
    (output/'events.json').write_text(json.dumps(dict(source_sha256=saved['source_sha256'],events=reviewer.events,assessment=reviewer.report()),indent=2)+'\n')
    result=dict(frames=decoded,fps=saved['fps'],duration_seconds=decoded/saved['fps'],box_observation_totals=dict(totals),
                event_count=len(reviewer.events),events=reviewer.events,assessment=reviewer.report(),
                source_sha256=saved['source_sha256'],annotated_sha256=sha(output/'annotated.mp4'),
                training_performed=bool(args.product_weight),deployed=False,manual_event_times=False,manual_boxes=False,independent_accuracy=False)
    (output/'candidate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
