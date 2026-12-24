"""Audit the full MERL inventory; run fixed V4 on three already-seen subjects."""
import csv,json,html
from collections import Counter
from pathlib import Path
import cv2,torch
from run_real_store_videos import ROOT,sha,run_one
from associate_real_products import run_video,CONFIG
from merl_action_labels import read_intervals,active_slots
OUT=ROOT/'outputs/merl_transfer_review_v1'
MODEL=ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt'

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite MERL transfer review')
 OUT.mkdir();sources=ROOT/'data/MERL_Shopping_Dataset/videos';labels=ROOT/'data/MERL_Shopping_Dataset/labels';inventory=[]
 for path in sorted(sources.glob('*.mp4')):
  label=labels/(path.stem.replace('_crop','')+'_label.mat');cap=cv2.VideoCapture(str(path));count=0;shape=None;fps=cap.get(cv2.CAP_PROP_FPS);declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  while True:
   ok,im=cap.read()
   if not ok:break
   if shape is not None and shape!=im.shape[:2]:raise ValueError('Changing source dimensions')
   shape=im.shape[:2];count+=1
  cap.release()
  if not count or fps<=0 or not label.is_file():raise ValueError('Missing or invalid source/label')
  intervals=read_intervals(label,count,1)
  inventory.append(dict(source=str(path.relative_to(ROOT)),sha256=sha(path),label=str(label.relative_to(ROOT)),label_sha256=sha(label),decoded_frames=count,declared_frames=declared,declared_minus_decoded=declared-count,width=shape[1],height=shape[0],fps=fps,intervals=intervals,subject=path.stem.split('_')[0]))
  if len(inventory)%20==0:print('Audited',len(inventory),'videos',flush=True)
 extra=sorted(str(p.relative_to(ROOT)) for p in labels.glob('*.mat') if not (sources/(p.stem.replace('_label','')+'_crop.mp4')).exists())
 audit=dict(videos=len(inventory),mat_files=len(list(labels.glob('*.mat'))),orphan_labels=extra,decoded_frames=sum(r['decoded_frames'] for r in inventory),intervals=sum(len(r['intervals']) for r in inventory),index_convention='Explicit assumption: MATLAB labels are 1-based, endpoints inclusive. Raw endpoints preserved; no official local indexing documentation found. Boundary alignment needs source confirmation.',action_names='Slots 1–5 kept as numeric label slots. Official page lists five action names but local cell-to-name mapping not independently confirmed.',sources=inventory)
 (OUT/'inventory.json').write_text(json.dumps(audit,indent=2));print('Inventory complete',audit['videos'],audit['decoded_frames'],audit['intervals'],flush=True)
 chosen=[r for r in inventory if Path(r['source']).name in {'32_1_crop.mp4','33_1_crop.mp4','34_1_crop.mp4'}]
 if len(chosen)!=3:raise ValueError('Missing representative sources')
 plan=dict(selected_sources=[r['source'] for r in chosen],selection='First takes from already-seen MERL subjects 32–34; no newly reserved subjects consumed',model=str(MODEL.relative_to(ROOT)),model_sha256=sha(MODEL),person_model_sha256=sha(ROOT/'yolo11n.pt'),person_imgsz=640,product_imgsz=480,confidence=.25,nms_iou=.5,crop_memory_frames=0,association_settings=CONFIG,label_index_base=1,endpoints='inclusive assumption; see inventory notes',independent_evaluation=False,training_overlap='MERL model subjects previously reviewed; real V4 trained on user videos, but these are seen development comparison subjects',action_recognition=False)
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));run=OUT/'detections';run.mkdir();torch.set_num_threads(4);summaries=[];checks=[]
 for info in chosen:
  s,c=run_one(info,MODEL,run,640,0);summaries.append(s);checks.append(c)
 summary=dict(status='complete',summaries=summaries,frames_processed=sum(s['frames_processed'] for s in summaries),verified_output_frames=sum(c['output_decoded_frames'] for c in checks))
 (run/'summary.json').write_text(json.dumps(summary,indent=2));associations=OUT/'associations';associations.mkdir();results=[]
 for s,info in zip(summaries,chosen):
  result=run_video(run,associations,s,True);results.append(result)
  folder=associations/Path(s['source']).stem
  with (folder/'ground_truth_label_slots.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['frame','time_seconds_approx','ground_truth_label_slots','label_index_base_assumption'])
   for frame in range(s['frames_processed']):w.writerow([frame,round(frame/s['fps'],6),'|'.join(map(str,active_slots(info['intervals'],frame))),1])
  # Add source action-label slots to existing associated video, clearly marked as GT.
  cap=cv2.VideoCapture(str(folder/'associated.mp4'));writer=cv2.VideoWriter(str(folder/'with_label_slots.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(s['width'],s['height']));n=0
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open action overlay output')
  while True:
   ok,im=cap.read()
   if not ok:break
   slots=active_slots(info['intervals'],n);text='SOURCE GT slots: '+(','.join(map(str,slots)) if slots else 'none')+' | 1-based/inclusive assumption'
   cv2.rectangle(im,(0,82),(s['width'],109),(20,20,20),-1);cv2.putText(im,text,(12,101),0,.48,(255,230,150),1);writer.write(im)
   name=f'frame_{n:06}.jpg'
   if name in s['samples']:cv2.imwrite(str(folder/('gt_'+name)),im)
   n+=1
  cap.release();writer.release();cap=cv2.VideoCapture(str(folder/'with_label_slots.mp4'));verified=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape[:2]!=(s['height'],s['width']):raise ValueError('Action overlay dimensions changed')
   verified+=1
  cap.release()
  if verified!=s['frames_processed'] or n!=verified:raise ValueError('Action overlay frame count mismatch')
  result['action_overlay_verified_frames']=verified
  print('Associated and GT overlay verified',result['video'],verified,flush=True)
 report=dict(status='complete',inventory_videos=audit['videos'],inventory_frames=audit['decoded_frames'],selected=results,independent_evaluation=False,association_accuracy=None,action_accuracy=None,scope='Transfer diagnosis only. Source action labels are annotations, not predictions; product/person ownership ground truth absent. All historical data/models unchanged.')
 (OUT/'report.json').write_text(json.dumps(report,indent=2));cards=[]
 for s,r in zip(summaries,results):
  stem=r['video'];cards.append(f'<section><h2>{stem}</h2><p>{r["status_counts"]}</p><p><a href="associations/{stem}/with_label_slots.mp4">Full video: V4 + association + source GT slots</a> · <a href="associations/{stem}/associations.csv">Association CSV</a> · <a href="associations/{stem}/ground_truth_label_slots.csv">Source action-label timeline</a></p>'+''.join(f'<img src="associations/{stem}/gt_{name}" width="460">' for name in s['samples'])+'</section>')
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL transfer review</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}a{color:#9ce}img{max-width:48%;margin:4px}</style><h1>MERL dataset transfer review</h1><p>All 106 local videos audited. Three previously reviewed subjects processed with fixed real-video V4. Labels shown as numeric slots because cell-to-name mapping and exact index convention require source confirmation. GT is not predicted action recognition. Links are experimental proximity, not verified ownership.</p><p><a href="inventory.json">Full 106-video inventory and raw intervals</a> · <a href="report.json">Run verification</a></p>'+''.join(cards))
 print('Complete',OUT,flush=True)
if __name__=='__main__':main()
