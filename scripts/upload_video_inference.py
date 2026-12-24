"""Fixed-model processing of one private uploaded recording, without training."""
import hashlib,json,os,subprocess,time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO
from run_real_store_videos import crop_windows,merge,sha
from product_nested_duplicates_v1 import suppress_nested_duplicates
from placement_events_v1 import PlacementReviewer,match_pose,POLICY,iou

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/upload_inference_v2.json'
COLORS={'person':(255,174,80),'held_product':(47,247,190),'shopping_basket':(60,190,255),'personal_bag':(90,185,255)}
LABELS={'person':'Person','held_product':'Product','shopping_basket':'Basket','personal_bag':'Bag candidate'}

class AnalysisFailure(Exception):pass
class AnalysisCancelled(Exception):pass

def checked_process(arguments,log,stop,timeout=900):
    with log.open('wb') as output:
        process=subprocess.Popen(arguments,stdin=subprocess.DEVNULL,stdout=output,stderr=output)
        started=time.monotonic()
        try:
            while process.poll() is None:
                if stop.is_set():raise AnalysisCancelled()
                if time.monotonic()-started>timeout:raise AnalysisFailure('Video processing took too long. Please use a shorter recording.')
                time.sleep(.15)
            if process.returncode:raise AnalysisFailure('This recording could not be decoded or encoded. Try an MP4 recording with H.264 video.')
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()

def normalized_video(source,target,folder,config,stop):
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    filters=f"scale=w='min({config['max_dimension']},iw)':h='min({config['max_dimension']},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,pad=w='max(480,iw)':h='max(480,ih)':x=(ow-iw)/2:y=(oh-ih)/2:color=black,fps={config['normalization_fps']}"
    args=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-max_alloc','268435456','-threads','2',
          '-protocol_whitelist','file,pipe','-format_whitelist','mov,mp4,matroska,webm,avi,mpeg,mpegts,ogg,asf',
          '-i',str(source),'-t',str(config['max_seconds']+1),'-map','0:v:0','-map','0:a:0?',
          '-vf',filters,'-c:v','libx264','-preset','veryfast','-crf','20','-maxrate','2M','-bufsize','4M',
          '-pix_fmt','yuv420p','-c:a','aac','-b:a','96k','-movflags','+faststart',str(target)]
    checked_process(args,folder/'normalization.log',stop)
    cap=cv2.VideoCapture(str(target))
    info=dict(width=int(cap.get(3)),height=int(cap.get(4)),fps=float(cap.get(5)),frames=int(cap.get(7)))
    opened=cap.isOpened();cap.release()
    if not opened or min(info['width'],info['height'],info['frames'])<=0:raise AnalysisFailure('No readable video frames were found.')
    if info['frames']/info['fps']>config['max_seconds']+.01:raise AnalysisFailure('Choose a recording no longer than five minutes.')
    if info['fps']!=config['normalization_fps'] or min(info['width'],info['height'])<480:raise AnalysisFailure('Video normalization failed.')
    return info

def event_evidence_clips(annotated,events,folder,info,config,stop):
    """Export bounded, private playback context for each unvalidated proposal."""
    import re
    files=[];ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for event in events:
        if not re.fullmatch(r'event-\d{4}',event['id']):raise ValueError('Invalid event ID')
        start=max(0,event['start_frame']/info['fps']-config['clip_before_seconds'])
        end=min(info['frames']/info['fps'],event['time_seconds']+config['clip_after_seconds'])
        start=max(start,end-12)
        if end<=start:raise ValueError('Invalid event clip interval')
        name=event['id']+'.mp4'
        checked_process([ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-threads','2','-ss',str(start),'-i',str(annotated),'-t',str(end-start),'-c:v','libx264','-preset','veryfast','-crf','23','-c:a','aac','-movflags','+faststart',str(folder/name)],folder/(event['id']+'.log'),stop)
        check=cv2.VideoCapture(str(folder/name));decoded=0
        while True:
            if stop.is_set():check.release();raise AnalysisCancelled()
            ok,_=check.read()
            if not ok:break
            decoded+=1
        check.release()
        if not decoded:raise AnalysisFailure('The event evidence clip could not be verified.')
        event.update(clip_file=name,clip_start_seconds=round(start,6),clip_end_seconds=round(end,6))
        files.append(dict(name=name,sha256=sha(folder/name)))
    return files

def encode_annotated_video(intermediate,normalized,target,info,log,stop):
    """The video determines export duration; short audio must not truncate frames."""
    duration=info['frames']/info['fps']
    checked_process([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-y','-threads','2',
                     '-i',str(intermediate),'-i',str(normalized),'-map','0:v:0','-map','1:a:0?',
                     '-c:v','libx264','-preset','veryfast','-crf','21','-maxrate','2M','-bufsize','4M',
                     '-pix_fmt','yuv420p','-c:a','copy','-t',str(duration),'-movflags','+faststart',str(target)],log,stop)

class UploadInference:
    def __init__(self,config_path=CONFIG):
        self.config_path=Path(config_path);self.config=json.loads(self.config_path.read_text())
        self.signature=hashlib.sha256(json.dumps(self.config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.verify()
        torch.set_num_threads(4);cv2.setNumThreads(2)
        self.products=YOLO(str(ROOT/self.config['weights']['held_product']['path']))
        self.baskets=YOLO(str(ROOT/self.config['weights']['shopping_basket']['path']))
        self.pose=YOLO(str(ROOT/self.config['weights']['pose']['path'])) if self.config.get('placement_review',{}).get('enabled') else None
        self.bags=YOLO(str(ROOT/self.config['weights']['person']['path'])) if self.pose else None
        if self.products.names!={0:'held_product'} or self.baskets.names!={0:'shopping_basket'}:raise ValueError('Unexpected model classes')

    def verify(self):
        for name,info in self.config['weights'].items():
            if sha(ROOT/info['path'])!=info['sha256']:raise ValueError(f'Frozen {name} model differs')
        if sha(ROOT/self.config['postprocessor'])!=self.config['postprocessor_sha256']:raise ValueError('Frozen duplicate policy differs')
        policy=self.config.get('placement_review')
        if policy and sha(ROOT/policy['policy_path'])!=policy['policy_sha256']:raise ValueError('Frozen event policy differs')

    def process(self,source,folder,progress,stop):
        self.verify();config=self.config;source=Path(source);folder=Path(folder)
        progress('normalizing',2,0,0)
        normalized=folder/'source.mp4';info=normalized_video(source,normalized,folder,config,stop)
        reviewer=PlacementReviewer(info['width'],info['height'],info['fps']) if self.pose else None
        people=YOLO(str(ROOT/config['weights']['person']['path']))
        cap=cv2.VideoCapture(str(normalized));intermediate=folder/'annotated-intermediate.mp4'
        writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],(info['width'],info['height']))
        if not writer.isOpened():cap.release();raise AnalysisFailure('The annotated video could not be created.')
        rows=[];totals={key:0 for key in COLORS};n=0;bag_basket_conflicts=0
        try:
            while True:
                if stop.is_set():raise AnalysisCancelled()
                ok,frame=cap.read()
                if not ok:break
                started=time.perf_counter();detections=[];persons=[]
                result=people.track(frame,persist=True,tracker='bytetrack.yaml',classes=[0],conf=config['confidence'],iou=config['nms_iou'],imgsz=config['person_imgsz'],device='cpu',verbose=False)[0]
                for box in result.boxes:
                    coords=box.xyxy[0].tolist();identifier=int(box.id.item()) if box.id is not None else None
                    confidence=float(box.conf.item());persons.append([*coords,identifier if identifier is not None else -1,confidence])
                    detections.append(dict(box=coords,confidence=confidence,track_id=identifier,**{'class':'person'}))
                windows=crop_windows(persons,info['width'],info['height']);proposals=[]
                if windows:
                    results=self.products.predict([frame[b:d,a:c] for (a,b,c,d),_ in windows],conf=config['confidence'],iou=config['nms_iou'],imgsz=config['product_imgsz'],device='cpu',verbose=False)
                    for ((a,b,c,d),_),prediction in zip(windows,results):
                        data=suppress_nested_duplicates(prediction.boxes.data.cpu().numpy()).copy();data[:,[0,2]]+=a;data[:,[1,3]]+=b;proposals.extend(data.tolist())
                for a,b,c,d,confidence,_ in merge(proposals,conf=config['confidence'],iou=config['nms_iou']):
                    detections.append(dict(box=[float(v) for v in (a,b,c,d)],confidence=float(confidence),track_id=None,**{'class':'held_product'}))
                result=self.baskets.predict(frame,conf=config['confidence'],iou=config['basket_nms_iou'],imgsz=config['basket_imgsz'],device='cpu',verbose=False)[0]
                for box in result.boxes:detections.append(dict(box=box.xyxy[0].tolist(),confidence=float(box.conf.item()),track_id=None,**{'class':'shopping_basket'}))
                pose_people=[]
                if reviewer and n%POLICY['sample_stride']==0:
                    prediction=self.pose.predict(frame,conf=.35,imgsz=640,device='cpu',verbose=False)[0]
                    pose_rows=[]
                    if prediction.keypoints is not None:
                        for box,points in zip(prediction.boxes, prediction.keypoints.data.cpu().tolist()):pose_rows.append(dict(box=box.xyxy[0].tolist(),keypoints=points))
                    pose_people=match_pose([d for d in detections if d['class']=='person'],pose_rows)
                    prediction=self.bags.predict(frame,classes=[24,26,28],conf=POLICY['bag_confidence'],imgsz=640,device='cpu',verbose=False)[0]
                    bag_rows=[]
                    for box in prediction.boxes:
                        row=dict(box=box.xyxy[0].tolist(),confidence=float(box.conf.item()),bag_type=self.bags.names[int(box.cls.item())],track_id=None,**{'class':'personal_bag'})
                        if any(iou(row['box'],basket['box'])>.25 for basket in detections if basket['class']=='shopping_basket'):
                            bag_basket_conflicts+=1;continue
                        bag_rows.append(row);detections.append(row)
                    reviewer.step(n,pose_people,[d for d in detections if d['class']=='held_product'],bag_rows,[d for d in detections if d['class']=='shopping_basket'])
                elapsed=(time.perf_counter()-started)*1000
                for det in detections:
                    a,b,c,d=det['box'];a=max(0.,min(float(a),info['width']-1.));b=max(0.,min(float(b),info['height']-1.));c=min(float(info['width']),max(a+.01,float(c)));d=min(float(info['height']),max(b+.01,float(d)))
                    det['box']=[a,b,c,d];kind=det['class'];totals[kind]+=1
                    color=COLORS[kind];x1,y1,x2,y2=map(round,det['box']);cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    label=f"{LABELS[kind]} {det['confidence']:.0%}";font=.5;size,_=cv2.getTextSize(label,0,font,1);label_y=max(size[1]+6,y1-5)
                    cv2.rectangle(frame,(x1,label_y-size[1]-5),(min(info['width'],x1+size[0]+8),label_y+4),(15,20,24),-1);cv2.putText(frame,label,(x1+4,label_y),0,font,color,1,cv2.LINE_AA)
                cv2.rectangle(frame,(0,0),(info['width'],42),(13,16,19),-1);cv2.putText(frame,'SIGMOIX AI / EXPERIMENTAL ANALYSIS',(12,28),0,.57,(190,247,47),1,cv2.LINE_AA)
                writer.write(frame);rows.append(dict(frame=n,time=round(n/info['fps'],6),detections=detections,inference_ms=round(elapsed,3),pose_people=pose_people))
                n+=1
                if n%12==0:progress('detecting',min(85.,5+80*n/max(n,info['frames'])),n,max(n,info['frames']))
        finally:cap.release();writer.release()
        if not n:raise AnalysisFailure('No readable video frames were found.')
        if n!=info['frames']:raise AnalysisFailure('The normalized video could not be decoded completely. Please try another recording.')
        progress('encoding',88,n,n)
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();annotated=folder/'annotated.mp4'
        encode_annotated_video(intermediate,normalized,annotated,dict(info,frames=n),folder/'encoding.log',stop)
        # Fully decode the output so corrupt/truncated results are never published.
        check=cv2.VideoCapture(str(annotated));decoded=0
        while True:
            if stop.is_set():check.release();raise AnalysisCancelled()
            ok,im=check.read()
            if not ok:break
            if im.shape[:2]!=(info['height'],info['width']):check.release();raise AnalysisFailure('Output verification failed.')
            decoded+=1
        check.release()
        if decoded!=n:raise AnalysisFailure('Output video verification failed.')
        source_hash=sha(source)
        event_files=[];event_report=None
        if reviewer:
            progress('events',91,n,n)
            event_files=event_evidence_clips(annotated,reviewer.events,folder,dict(info,frames=n),config['placement_review'],stop)
            event_report=dict(schema_version=1,source_sha256=source_hash,model_signature=self.signature,events=reviewer.events,assessment=dict(reviewer.report(),bag_basket_conflicts_suppressed=bag_basket_conflicts),accuracy_evaluated=False)
            (folder/'events.json').write_text(json.dumps(event_report,indent=2,allow_nan=False))
        data=dict(schema_version=1,fps=info['fps'],width=info['width'],height=info['height'],total_frames=n,frames=rows,source_sha256=source_hash,model_signature=self.signature,
                  experimental=True,note='Actual inference on this uploaded recording. Confidence is a model score; no ground-truth accuracy, ownership or placement is inferred.')
        detection_file=folder/'detections.json';detection_file.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
        summary=dict(schema_version=1,source_sha256=source_hash,normalized_sha256=sha(normalized),detections_sha256=sha(detection_file),annotated_sha256=sha(annotated),model_signature=self.signature,
                     video=dict(info,frames=n,duration_seconds=n/info['fps']),counts=totals,
                     models={key:dict(name={'person':'YOLO11n','held_product':'Corrected held-product YOLO','shopping_basket':'Experimental basket YOLO','pose':'YOLO11n-pose'}[key],sha256=value['sha256']) for key,value in config['weights'].items()},
                     confidence_threshold=config['confidence'],experimental=True,accuracy_evaluated=False,runner_sha256=sha(Path(__file__)),postprocessor_sha256=config['postprocessor_sha256'],
                     note='Detection totals are per-frame boxes, not unique objects. Video is normalized to 24 FPS, at most 1920px per side. Temporal events are unvalidated review proposals; no verified insertion, intent or theft inference.')
        if event_report:
            summary.update(event_schema_version=1,events_sha256=sha(folder/'events.json'),event_files=event_files,event_assessment=event_report['assessment'],event_policy_sha256=config['placement_review']['policy_sha256'])
        (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
        for name in artifact_names(summary):
            if (folder/name).stat().st_size>config['max_result_bytes']:raise AnalysisFailure('The processed result is too large. Please use a shorter recording.')
        return summary

def artifact_names(summary):
    names=['source.mp4','annotated.mp4','detections.json','summary.json']
    if summary.get('event_schema_version')==1:
        import re
        names.append('events.json')
        clips=summary.get('event_files',[])
        if len(clips)>POLICY['max_events']:raise ValueError('Too many event clips')
        for clip in clips:
            if not re.fullmatch(r'event-\d{4}\.mp4',clip['name']):raise ValueError('Invalid event clip name')
            names.append(clip['name'])
    if len(set(names))!=len(names):raise ValueError('Duplicate result filename')
    return names
