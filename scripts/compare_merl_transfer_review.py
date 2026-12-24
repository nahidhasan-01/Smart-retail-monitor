"""Compare fixed models on existing, provisional MERL annotations."""
import csv,json,shutil
from collections import defaultdict
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
OUT=ROOT/'outputs/merl_transfer_review_v1'

def main():
 benchmark=ROOT/'outputs/aisle_multisession_review';labels=json.loads((benchmark/'annotations.json').read_text());v5=json.loads((benchmark/'evaluation.json').read_text());plan=json.loads((OUT/'plan.json').read_text());weights=ROOT/plan['model'];torch.set_num_threads(4);model=YOLO(str(weights));directory=OUT/'benchmark_comparison';directory.mkdir(exist_ok=False)
 raw=defaultdict(list);run=OUT/'detections'
 for video in ['32_1_crop','33_1_crop','34_1_crop']:
  for r in csv.DictReader(open(run/video/'detections.csv')):
   if r['class']=='held_product':raw[(video,int(r['frame']))].append(([float(r[k]) for k in ['x1','y1','x2','y2']],float(r['confidence'])))
 rows=[];cards=[];queue=[]
 for r in labels['rows']:
  if r['excluded']:continue
  im=cv2.imread(str(benchmark/r['image']));assert im.shape[:2]==(350,920)
  prediction=model.predict(im,conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)[0];pred=[(v[:4],v[4]) for v in prediction.boxes.data.tolist()]
  projected=[]
  for (a,b,c,d),confidence in raw[(Path(r['source']).stem,r['frame'])]:
   if 330<=(b+d)/2<680:projected.append(([a,max(0,b-330),c,min(350,d-330)],confidence))
  direct=score(r['boxes_xyxy'],pred);runtime=score(r['boxes_xyxy'],projected)
  row=dict(index=r['index'],source=r['source'],frame=r['frame'],targets=len(r['boxes_xyxy']),v4_direct_crop=direct,v4_person_windows=runtime);rows.append(row)
  pic=prediction.plot()
  for a,b,c,d in r['boxes_xyxy']:cv2.rectangle(pic,(round(a),round(b)),(round(c),round(d)),(0,220,255),1)
  name=f'sample_{r["index"]:02}.jpg';cv2.imwrite(str(directory/name),pic)
  cards.append(f'<article><h2>Subject {r["group"]}, frame {r["frame"]}</h2><p>V4 on same reviewed crop: {direct}; V4 runtime windows: {runtime}. Yellow: provisional AI target; blue: V4 predictions.</p><img src="{name}" width="920"></article>')
  if runtime['fn'] or runtime['fp']:queue.append(dict(**row,review_image='benchmark_comparison/'+name,annotation_status='existing_AI_labels_human_review_pending',next_action='Inspect full raw frame/adjacent frames for product visibility, window coverage and association truth. No automatic new training labels.'))
 result=dict(scope='Existing 38 usable AI-reviewed lower-aisle crops, 28 targets; 10 pre-existing excluded frames. Previously seen MERL subjects, no independent claim. V5 is MERL-specific and V4 is real-video-specific; fixed deployed preprocessing/settings differ.',v5_existing_direct_crop=v5['metrics'],v4_direct_same_crop=total_scores(rows,'v4_direct_crop'),v4_runtime_windows_in_reviewed_roi=total_scores(rows,'v4_person_windows'),settings=dict(v5='Existing selected MERL V5: input960, conf.25 NMS.25 on lower aisle crop',v4_direct='Real V4: input480 conf.25 NMS.5 on same lower aisle crop',v4_runtime='Real V4: full-frame person640 then480px windows/input480, conf.25/global NMS.5; predictions restricted to reviewed lower ROI'),annotation_sha256=sha(benchmark/'annotations.json'),existing_v5_evaluation_sha256=sha(benchmark/'evaluation.json'),v4_sha256=sha(weights),rows=rows,independent_evaluation=False)
 if result['v4_runtime_windows_in_reviewed_roi']['tp']<result['v5_existing_direct_crop']['tp']:result['recommendation']='Keep MERL-specific V5 as the MERL reference; real-video V4 has weaker observed transfer. Do not replace it or combine incompatible training annotations without review.'
 else:result['recommendation']='Review per-frame errors before any MERL model promotion; different preprocessing and provisional labels limit direct conclusions.'
 (OUT/'comparison.json').write_text(json.dumps(result,indent=2));(OUT/'annotation_priority_queue.json').write_text(json.dumps(queue,indent=2))
 (directory/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL V4 transfer comparison</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}img{max-width:100%}</style><h1>MERL transfer diagnostic</h1><p>Existing provisional AI labels; not independent accuracy. Direct-crop and person-window pipelines see different context. No retraining or threshold selection.</p><pre>'+json.dumps({k:v for k,v in result.items() if k not in ['rows']},indent=2)+'</pre>'+''.join(cards))
 page=OUT/'index.html';s=page.read_text().replace('<h1>MERL dataset transfer review</h1>','<h1>MERL dataset transfer review</h1><p><a href="benchmark_comparison/index.html">V4 versus existing MERL-specific model: labeled comparison and failures</a></p>');page.write_text(s)
 print(json.dumps({k:v for k,v in result.items() if k not in ['rows']},indent=2))
if __name__=='__main__':main()
