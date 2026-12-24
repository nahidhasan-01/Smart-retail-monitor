"""Change person detections only; reuse byte-identical MERL V5 product observations."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha,verify_output
from associate_real_products import run_video,read_detections
from report_real_store_video_run import score,total_scores
OUT=ROOT/'outputs/merl_person_association_v2'
BASE=ROOT/'outputs/merl_association_v1'

def main():
 experiment=ROOT/'outputs/experiments/merl_people_v1_nms045';gate=json.loads((experiment/'report.json').read_text())
 if not gate['passes_development_gate']:raise ValueError('Candidate did not pass development comparison')
 if OUT.exists():raise ValueError('Refusing to overwrite run')
 OUT.mkdir();inputs=BASE/'normalized_input';infos=json.loads((inputs/'summary.json').read_text())['summaries'];weights=ROOT/gate['candidate'];torch.set_num_threads(4);detout=OUT/'detections';detout.mkdir();assoc=OUT/'associations';assoc.mkdir();summaries=[];results=[]
 plan=dict(candidate=gate['candidate'],candidate_sha256=sha(weights),baseline_person_sha256=sha(ROOT/'yolo11n.pt'),person_confidence=.25,person_imgsz=640,person_nms_iou=.45,product_policy='Reuse every preserved MERL V5 product CSV row with same frame, coordinates, score and ID. No product inference or training changes.',product_input_hashes={Path(s['source']).stem:sha(inputs/Path(s['source']).stem/'detections.csv') for s in infos},source_hashes={s['source']:sha(ROOT/s['source']) for s in infos},scope='Development only; original NMS0.7 experiment failed duplicate gate. NMS0.45 is a documented post-diagnosis adjustment. Three check subjects seen during development. No independent accuracy or ownership claim.',default_changed=False)
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
 for info in infos:
  stem=Path(info['source']).stem;folder=detout/stem;folder.mkdir();old=read_detections(inputs/stem/'detections.csv',info['frames_processed'],920,680);model=YOLO(str(weights));cap=cv2.VideoCapture(str(ROOT/info['source']));writer=cv2.VideoWriter(str(folder/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],(920,680));counts=Counter();presence=Counter();total=0
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open input/output video')
  try:
   with (folder/'detections.csv').open('w',newline='') as f,(folder/'frame_counts.csv').open('w',newline='') as ff:
    w=csv.writer(f);w.writerow(['frame','time_seconds_approx','class','track_id','confidence','x1','y1','x2','y2']);fw=csv.writer(ff);fw.writerow(['frame','person_count','held_product_count'])
    while True:
     ok,im=cap.read()
     if not ok:break
     if im.shape[:2]!=(680,920):raise ValueError('Source dimensions changed')
     predicted=model.track(im,persist=True,classes=[0],conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0];people=[]
     for b in predicted.boxes:
      people.append(dict(box=b.xyxy[0].tolist(),confidence=float(b.conf.item()),track_id=int(b.id.item()) if b.id is not None else None))
     products=old[total]['held_product'];fw.writerow([total,len(people),len(products)])
     for kind,items,color in [('person',people,(255,170,40)),('held_product',products,(40,255,70))]:
      counts[kind]+=len(items);presence[kind]+=bool(items)
      for row in items:
       a,b,c,d=row['box'];w.writerow([total,round(total/info['fps'],6),kind,row['track_id'] if row['track_id'] is not None else '',row['confidence'],a,b,c,d]);cv2.rectangle(im,(round(a),round(b)),(round(c),round(d)),color,2);cv2.putText(im,f'{kind} {row["track_id"] if row["track_id"] is not None else "?"} {row["confidence"]:.2f}',(round(a),max(45,round(b)-5)),0,.48,color,1)
     cv2.rectangle(im,(0,0),(920,54),(20,20,20),-1);cv2.putText(im,'MERL DEVELOPMENT | overhead person candidate + fixed V5 products',(12,23),0,.55,(255,255,255),1);cv2.putText(im,'NMS0.45 follow-up; no verified ownership or actions',(12,46),0,.5,(0,220,255),1);writer.write(im)
     name=f'frame_{total:06}.jpg'
     if name in info['samples']:cv2.imwrite(str(folder/name),im)
     total+=1
     if total%1000==0:print(stem,total,flush=True)
  finally:cap.release();writer.release()
  if total!=info['frames_processed']:raise ValueError('Source frame count differs')
  s=dict(info,detections_by_class=dict(counts),frames_with_detections=dict(presence));(folder/'summary.json').write_text(json.dumps(s,indent=2));verify_output(folder,s);summaries.append(s)
  # Check that no product was added, removed, modified or reassigned by this stage.
  current=read_detections(folder/'detections.csv',total,920,680)
  for frame in range(total):
   for key in ['box','confidence','track_id']:
    if [x[key] for x in current[frame]['held_product']]!=[x[key] for x in old[frame]['held_product']]:raise ValueError('Product observations changed')
  r=run_video(detout,assoc,s,True);results.append(r);print('Verified association',stem,total,r['status_counts'],flush=True)
 (detout/'summary.json').write_text(json.dumps(dict(status='complete',summaries=summaries),indent=2));checks=[r for r in json.loads((ROOT/'data/retail/merl_people_v1/frames.json').read_text()) if r['split']=='check'];comparisons=[]
 for r in checks:
  stem=Path(r['source']).stem;old=read_detections(inputs/stem/'detections.csv',next(s['frames_processed'] for s in infos if Path(s['source']).stem==stem),920,680);new=read_detections(detout/stem/'detections.csv',next(s['frames_processed'] for s in infos if Path(s['source']).stem==stem),920,680)
  values={name:score(r['boxes_xyxy'],[(p['box'],p['confidence']) for p in data[r['frame']]['person']]) for name,data in [('baseline',old),('candidate',new)]};comparisons.append(dict(index=r['index'],subject=r['subject'],**values))
 baseline=json.loads((BASE/'report.json').read_text());report=dict(status='complete',frames=sum(s['frames_processed'] for s in summaries),verified_output_frames=sum(r['verified_output_frames'] for r in results),videos=results,baseline_videos=baseline['videos'],actual_full_run_check_counts={name:total_scores(comparisons,name) for name in ['baseline','candidate']},actual_full_run_rows=comparisons,product_observations_unchanged=True,independent_evaluation=False,human_verified=False,association_accuracy=None,default_changed=False)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));cards=[]
 for s,r in zip(summaries,results):
  stem=r['video'];cards.append(f'<section><h2>{stem}</h2><p>{r["status_counts"]}</p><p><a href="associations/{stem}/associated.mp4">Candidate person + fixed MERL products + association</a> · <a href="../merl_association_v1/associations/{stem}/associated.mp4">Preserved baseline video</a> · <a href="associations/{stem}/associations.csv">Association CSV</a></p>'+''.join(f'<img src="associations/{stem}/{name}" width="460">' for name in s['samples'])+'</section>')
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL overhead person improvement</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}a{color:#9ce}img{max-width:48%;margin:4px}</style><h1>Overhead-person candidate + unchanged MERL products</h1><p>Small AI-reviewed development experiment, not independent accuracy. Post-diagnosis NMS0.45 variant; original NMS0.7 run failed duplicate-box gate. Association links show geometry/temporal support, not ownership or actions.</p><p><a href="../experiments/merl_people_v1/index.html">Original experiment</a> · <a href="../experiments/merl_people_v1_nms045/index.html">NMS follow-up comparison</a> · <a href="report.json">Full-run diagnostics</a></p>'+''.join(cards));print('Complete',OUT,flush=True)
if __name__=='__main__':main()
