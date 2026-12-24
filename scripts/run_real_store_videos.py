"""Full-video development run with person tracking and person-area product proposals."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def crop_windows(boxes,width,height):
    """Fixed 480-pixel square search windows; positions use person boxes only."""
    proposals={}
    for row in boxes:
        x1,y1,x2,y2=row[:4];person_id=row[4]
        centers=[.60] if y2-y1<500 else [.40,.72]
        for fraction in centers:
            left=max(0,min(width-480,round((x1+x2)/2-240)))
            top=max(0,min(height-480,round(y1+fraction*(y2-y1)-240)))
            proposals.setdefault((left,top,left+480,top+480),set()).add(person_id)
    return [(bounds,sorted(ids)) for bounds,ids in proposals.items()]


def merge(detections,conf=.25,iou=.5):
    data=np.asarray(detections,dtype=np.float32).reshape(-1,6)
    if not len(data):return data
    xywh=data[:,:4].copy();xywh[:,2:]-=xywh[:,:2]
    keep=cv2.dnn.NMSBoxes(xywh.tolist(),data[:,4].tolist(),conf,iou)
    return data[np.asarray(keep,dtype=int).reshape(-1)]


def tracker():
    return BYTETracker(IterableSimpleNamespace(tracker_type='bytetrack',track_high_thresh=.25,
        track_low_thresh=.1,new_track_thresh=.25,track_buffer=30,match_thresh=.8,fuse_score=True))


def search_context(person_rows,cache,frame,memory):
    """Retain search context briefly, without inventing person detections or ownership."""
    current={int(r[4]) for r in person_rows if r[4]>=0}
    for row in person_rows:
        if row[4]>=0:cache[int(row[4])]=(list(row),frame)
    for identifier in list(cache):
        if frame-cache[identifier][1]>memory:del cache[identifier]
    stale=[(row,frame-seen) for identifier,(row,seen) in cache.items() if identifier not in current]
    ages={int(r[4]):0 for r in person_rows}
    ages.update({int(row[4]):age for row,age in stale})
    return person_rows+[row for row,age in stale],ages,len(stale)


def verify_output(folder,summary):
    cap=cv2.VideoCapture(str(folder/'annotated.mp4'));count=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if im.shape[:2]!=(summary['height'],summary['width']):raise ValueError('Output dimensions differ')
        count+=1
    cap.release()
    if count!=summary['frames_processed']:raise ValueError('Output video decode count differs')
    counters=Counter();spans={};last_frame=-1
    with (folder/'detections.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            frame=int(r['frame']);kind=r['class'];score=float(r['confidence'])
            a,b,c,d=[float(r[k]) for k in ('x1','y1','x2','y2')]
            if not (0<=frame<count and kind in ('person','held_product') and 0<=score<=1 and
                    all(math.isfinite(v) for v in (a,b,c,d)) and 0<=a<c<=summary['width'] and 0<=b<d<=summary['height']):
                raise ValueError('Invalid exported detection')
            if frame<last_frame:raise ValueError('Detections out of order')
            last_frame=frame;counters[kind]+=1
            if r['track_id']:
                key=f"{kind}:{int(r['track_id'])}";s=spans.setdefault(key,dict(class_name=kind,track_id=int(r['track_id']),first_frame=frame,last_frame=frame,detection_frames=0,max_gap_frames=0))
                s['max_gap_frames']=max(s['max_gap_frames'],frame-s['last_frame']);s['last_frame']=frame;s['detection_frames']+=1
    if dict(counters)!=summary['detections_by_class']:raise ValueError('Detection totals differ')
    with (folder/'frame_counts.csv').open(newline='') as f:
        frame_rows=list(csv.DictReader(f))
    if len(frame_rows)!=count or any(int(r['frame'])!=i for i,r in enumerate(frame_rows)):raise ValueError('Per-frame coverage incomplete')
    if sum(int(r['person_count']) for r in frame_rows)!=counters['person'] or sum(int(r['held_product_count']) for r in frame_rows)!=counters['held_product']:raise ValueError('Frame/detection totals differ')
    result=dict(output_decoded_frames=count,detection_rows=sum(counters.values()),frame_count_rows=len(frame_rows),
        dimensions_verified=True,csv_verified=True,track_spans=list(spans.values()),
        unique_ids_by_class={kind:sum(s['class_name']==kind for s in spans.values()) for kind in ('person','held_product')},
        note='IDs and spans are tracking diagnostics only. ID switches/identity correctness cannot be scored without ground truth.')
    (folder/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run_one(info,weights,out,person_imgsz=640,crop_memory=0):
    source=ROOT/info['source'];folder=out/source.stem;folder.mkdir()
    if sha(source)!=info['sha256']:raise ValueError('Source recording hash differs')
    people=YOLO(str(ROOT/'yolo11n.pt'));products=YOLO(str(weights))
    if products.names!={0:'held_product'}:raise ValueError('Expected held_product weights')
    person_class=next(i for i,name in people.names.items() if name=='person')
    product_tracker=tracker();cap=cv2.VideoCapture(str(source));writer=None
    fps=cap.get(cv2.CAP_PROP_FPS);declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(3));height=int(cap.get(4))
    if not cap.isOpened() or not math.isfinite(fps) or fps<=0 or width<480 or height<480:raise ValueError('Invalid source geometry/FPS')
    total=0;counts=Counter();frames_with=Counter();started=time.perf_counter();samples=[];person_context_cache={};fallback_frames=0
    sample_frames={round((info['decoded_frames']-1)*x) for x in (0,.15,.3,.45,.6,.75,.9,.99)}
    try:
        writer=cv2.VideoWriter(str(folder/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        if not writer.isOpened():raise OSError('Cannot create annotated video')
        with (folder/'detections.csv').open('w',newline='') as df,(folder/'frame_counts.csv').open('w',newline='') as ff,(folder/'crop_proposals.csv').open('w',newline='') as cf:
            dw=csv.writer(df);dw.writerow(['frame','time_seconds_approx','class','track_id','confidence','x1','y1','x2','y2'])
            fw=csv.writer(ff);fw.writerow(['frame','time_seconds_approx','decoder_time_seconds','person_count','held_product_count','product_windows','fallback_contexts'])
            cw=csv.writer(cf);cw.writerow(['frame','x1','y1','x2','y2','search_context_person_ids_not_ownership','context_frame_ages'])
            while True:
                ok,frame=cap.read()
                if not ok:break
                if frame.shape[:2]!=(height,width):raise ValueError('Source dimensions changed')
                decoder_time=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                result=people.track(frame,persist=True,tracker='bytetrack.yaml',classes=[person_class],conf=.25,imgsz=person_imgsz,device='cpu',verbose=False)[0]
                person_rows=[]
                for box in result.boxes:
                    a,b,c,d=box.xyxy[0].tolist();pid=int(box.id.item()) if box.id is not None else -1
                    person_rows.append([a,b,c,d,pid,float(box.conf.item())])
                context_rows,context_ages,fallback_count=search_context(person_rows,person_context_cache,total,crop_memory)
                fallback_frames+=fallback_count>0
                windows=crop_windows(context_rows,width,height);proposals=[]
                if windows:
                    crops=[frame[b:d,a:c] for (a,b,c,d),_ in windows]
                    results=products.predict(crops,conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
                    for ((a,b,c,d),ids),res in zip(windows,results):
                        cw.writerow([total,a,b,c,d,' '.join(map(str,ids)),' '.join(f'{identifier}:{context_ages.get(identifier,0)}' for identifier in ids)])
                        data=res.boxes.data.cpu().numpy().copy();data[:,[0,2]]+=a;data[:,[1,3]]+=b
                        proposals.extend(data.tolist())
                products_merged=merge(proposals)
                tracks=product_tracker.update(Boxes(products_merged,(height,width)))
                id_by_detection={int(row[-1]):int(row[4]) for row in tracks}
                annotated=frame.copy();timestamp=round(total/fps,4)
                for kind,objects,color in [('person',person_rows,(255,170,40)),('held_product',products_merged,(60,255,80))]:
                    for index,obj in enumerate(objects):
                        if kind=='person':a,b,c,d,identifier,confidence=obj
                        else:a,b,c,d,confidence,_=obj;identifier=id_by_detection.get(index,-1)
                        a=max(0.,min(float(a),width-1.));b=max(0.,min(float(b),height-1.));c=max(a+.001,min(float(c),float(width)));d=max(b+.001,min(float(d),float(height)))
                        tid='' if identifier<0 else int(identifier);counts[kind]+=1
                        dw.writerow([total,timestamp,kind,tid,round(float(confidence),6),a,b,c,d])
                        cv2.rectangle(annotated,(round(a),round(b)),(min(width-1,round(c)),min(height-1,round(d))),color,2)
                        label=('person' if kind=='person' else 'product candidate')+f' {tid} {confidence:.2f}'
                        cv2.putText(annotated,label,(round(a),max(65,round(b)-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
                for kind,n in [('person',len(person_rows)),('held_product',len(products_merged))]:frames_with[kind]+=n>0
                fw.writerow([total,timestamp,round(decoder_time,6),len(person_rows),len(products_merged),len(windows),fallback_count])
                cv2.rectangle(annotated,(0,0),(width,54),(20,20,20),-1)
                cv2.putText(annotated,f'DEVELOPMENT | person + held-product candidates | frame {total}',(12,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                cv2.putText(annotated,'Separate tracks; ownership and placement recognition not implemented',(12,46),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,255),1)
                writer.write(annotated)
                if total in sample_frames:
                    name=f'frame_{total:06d}.jpg';cv2.imwrite(str(folder/name),annotated,[cv2.IMWRITE_JPEG_QUALITY,92]);samples.append(name)
                total+=1
                if total%500==0:print(f'{source.name}: {total}/{info["decoded_frames"]} frames; {time.perf_counter()-started:.1f}s elapsed',flush=True)
    finally:
        cap.release()
        if writer is not None:writer.release()
    if total!=info['decoded_frames']:raise ValueError(f'Sequential decode count changed: {total} vs {info["decoded_frames"]}')
    summary=dict(source=info['source'],source_sha256=info['sha256'],weights=str(weights.relative_to(ROOT)),weights_sha256=sha(weights),
        width=width,height=height,fps=fps,frames_processed=total,declared_frames=declared,declared_minus_decoded=declared-total,
        detections_by_class=dict(counts),frames_with_detections=dict(frames_with),samples=samples,
        elapsed_seconds=round(time.perf_counter()-started,2),product_search='480x480 person-context windows; no full-frame product pass',
        person_imgsz=person_imgsz,crop_memory_frames=crop_memory,frames_with_fallback_context=fallback_frames,
        crop_strategy='One window at 60% person height, or two at 40%/72% for persons >=500px tall; fixed 480px side, clamped to frame',
        thresholds=dict(person_confidence=.25,product_confidence=.25,product_nms_iou=.5),
        person_tracking='ByteTrack on full-frame people, separate from product ByteTrack after global NMS',
        timing='Input decoded sequentially; output is silent constant-FPS at nominal input FPS. Times are approximate. Container count discrepancies recorded, not hidden.',
        independent_evaluation=False,training_overlap=True,
        limitations='Experimental crop selector. Missing person detections beyond the context-memory limit cause missed search regions; products outside windows are not searched. Cached windows can drift during camera/person movement. No cached person boxes are drawn as detections. Camera movement, occlusion and small items can fragment tracks. Crop proximity does not establish ownership. No action recognition or alerts.')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    verification=verify_output(folder,summary)
    print(f'{source.name}: verified {total} annotated frames; detection counts {dict(counts)}',flush=True)
    return summary,verification


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-name',help='Optional single filename for a full-clip run')
    p.add_argument('--model',type=Path);p.add_argument('--person-imgsz',type=int,choices=[640,960],default=640)
    p.add_argument('--crop-memory-frames',type=int,default=0);args=p.parse_args()
    if not 0<=args.crop_memory_frames<=60:p.error('Crop memory must be 0–60 frames')
    if args.model:weights=args.model.resolve()
    else:
        latest=json.loads((ROOT/'outputs/real_product_latest_experiment.json').read_text());weights=ROOT/latest['weights']
        report=json.loads((ROOT/latest['experiment']/'report.json').read_text())
        if sha(weights)!=report['weights_sha256']:raise ValueError('Trained model changed')
    if not weights.is_file():raise ValueError('Missing weights')
    infos=json.loads((ROOT/'data/retail/real_products_pilot/sources.json').read_text())
    if args.source_name:
        infos=[i for i in infos if Path(i['source']).name==args.source_name]
        if not infos:raise ValueError('Unknown recording')
    out=ROOT/'outputs/real_store_video_runs'/('run_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
    (out/'plan.json').write_text(json.dumps(dict(sources=infos,weights=str(weights.relative_to(ROOT)),product_conf=.25,person_conf=.25,
        model_sha256=sha(weights),runner_sha256=sha(Path(__file__)),product_nms_iou=.5,product_imgsz=480,person_imgsz=args.person_imgsz,
        crop_memory_frames=args.crop_memory_frames,crop_side=480,all_decoded_frames=True,
        independent_evaluation=False,training_overlap=True),indent=2)+'\n')
    torch.set_num_threads(4);summaries=[];checks=[]
    print(f'Run directory: {out}',flush=True)
    for info in infos:
        summary,check=run_one(info,weights,out,args.person_imgsz,args.crop_memory_frames);summaries.append(summary);checks.append(check)
        (out/'progress.json').write_text(json.dumps(dict(completed=[s['source'] for s in summaries]),indent=2)+'\n')
    combined=dict(status='complete',run=str(out.relative_to(ROOT)),videos=len(summaries),frames_processed=sum(s['frames_processed'] for s in summaries),
        verified_output_frames=sum(c['output_decoded_frames'] for c in checks),independent_evaluation=False,training_overlap=True,
        summaries=summaries)
    (out/'summary.json').write_text(json.dumps(combined,indent=2)+'\n')
    cards=[]
    for s in summaries:
        stem=Path(s['source']).stem
        cards.append(f'<section><h2>{stem}</h2><p>{s["frames_processed"]} frames · all output frames verified</p><p><a href="{stem}/annotated.mp4">Open annotated video</a> · <a href="{stem}/summary.json">Run details</a> · <a href="{stem}/verification.json">Verification</a></p>'+''.join(f'<a href="{stem}/{name}"><img src="{stem}/{name}" width="480"></a>' for name in s['samples'])+'</section>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real-store full-video development run</title><style>body{font:17px system-ui;background:#18212b;color:#eee;margin:24px}a{color:#9ce}img{max-width:100%;margin:6px}section{margin:32px 0}</style><h1>Full-video development run</h1><p>These source videos overlap training data. Outputs demonstrate the pipeline, not accuracy on independent sessions. Blue boxes: people; green boxes: held-product candidates. Search windows use person boxes only. Separate track IDs do not establish ownership or placement events.</p>'+''.join(cards))
    (ROOT/'outputs/real_store_latest_video_run.json').write_text(json.dumps(dict(run=combined['run'],gallery=str((out/'index.html').relative_to(ROOT)),frames=combined['frames_processed'],independent_evaluation=False),indent=2)+'\n')
    print(json.dumps(dict(run=combined['run'],videos=combined['videos'],frames=combined['frames_processed'],verified=combined['verified_output_frames']),indent=2),flush=True)


if __name__=='__main__':main()
