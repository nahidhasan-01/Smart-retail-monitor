"""Diagnose existing related-development moments; never tune or promote a model."""
import csv, json, html
from collections import defaultdict
from pathlib import Path
import cv2, torch
from ultralytics import YOLO
from run_real_store_videos import merge, sha
from report_real_store_video_run import score, total_scores
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/held_product_overlap_v1'
MODEL=ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt'
LABELS=ROOT/'data/retail/real_held_products_development_v2/frames.json'
RUN=ROOT/'outputs/real_store_video_runs/run_10d0c16e'

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite diagnostic')
 OUT.mkdir();rows=json.loads(LABELS.read_text());windows=defaultdict(list);wanted=defaultdict(set)
 for r in rows:wanted[r['source']].add(r['frame'])
 for src,frames in wanted.items():
  with (RUN/Path(src).stem/'crop_proposals.csv').open() as f:
   for r in csv.DictReader(f):
    if int(r['frame']) in frames:windows[(src,int(r['frame']))].append([int(r[k]) for k in ('x1','y1','x2','y2')])
 plan=dict(model=str(MODEL.relative_to(ROOT)),model_sha256=sha(MODEL),labels_sha256=sha(LABELS),runner_sha256=sha(Path(__file__)),confidence=.25,model_nms_iou=.5,global_merge_iou=.5,imgsz=480,match_iou=.5,scope='Existing AI-reviewed related development/training moments; not independent accuracy. Frozen V4 detector and stored person windows. Basket inference disabled. Premerge counts include duplicated views and are diagnostic only.',input_hashes={str((RUN/Path(s).stem/'crop_proposals.csv').relative_to(ROOT)):sha(RUN/Path(s).stem/'crop_proposals.csv') for s in wanted})
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));torch.set_num_threads(4);model=YOLO(str(MODEL));raw={}
 for src,frames in wanted.items():
  cap=cv2.VideoCapture(str(ROOT/src));i=0
  while i<=max(frames):
   ok,im=cap.read()
   if not ok:raise ValueError('Incomplete source decode')
   if i in frames:raw[(src,i)]=im
   i+=1
  cap.release()
 results=[];cards=[]
 for r in rows:
  im=raw[(r['source'],r['frame'])];bounds=windows[(r['source'],r['frame'])];proposals=[]
  if bounds:
   ps=model.predict([im[b:d,a:c] for a,b,c,d in bounds],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
   for (a,b,c,d),p in zip(bounds,ps):
    v=p.boxes.data.cpu().numpy().copy();v[:,[0,2]]+=a;v[:,[1,3]]+=b;proposals.extend(v.tolist())
  kept=merge(proposals);a,b,c,d=r['crop_xyxy']
  def local(data):
   return [([max(0,float(x-a)),max(0,float(y-b)),min(480,float(z-a)),min(480,float(t-b))],float(conf)) for x,y,z,t,conf,_ in data if a<=(x+z)/2<c and b<=(y+t)/2<d]
  before=local(proposals);after=local(kept)
  gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
  pre=score(gt,before);post=score(gt,after)
  covered=[any(x1<=x+a and y1<=y+b and x2>=z+a and y2>=t+b for x1,y1,x2,y2 in bounds) for x,y,z,t in gt]
  rec=dict(index=r['index'],source=r['source'],frame=r['frame'],reference_boxes=gt,reference_count=len(gt),search_windows=bounds,reference_fully_in_one_window=covered,before_global_merge=pre,counts=post,global_merge_tp_loss=max(0,pre['tp']-post['tp']),predictions=after,proposals=before)
  results.append(rec);crop=im[b:d,a:c].copy()
  for x,y,z,t in gt:cv2.rectangle(crop,(round(x),round(y)),(round(z),round(t)),(0,220,255),2)
  for (x,y,z,t),conf in after:cv2.rectangle(crop,(round(x),round(y)),(round(z),round(t)),(60,255,80),2)
  cv2.imwrite(str(OUT/f"{r['index']:03}.jpg"),crop)
  cards.append((len(gt)>1,post['fn'],f'<article><h3>Moment {r["index"]}: {Path(r["source"]).name}, frame {r["frame"]}</h3><p>References {len(gt)}; TP {post["tp"]}, FP {post["fp"]}, FN {post["fn"]}; global-merge match loss {rec["global_merge_tp_loss"]}</p><img src="{r["index"]:03}.jpg" width="480"></article>'))
 multi=[r for r in results if r['reference_count']>1]
 summary=dict(all_moments=total_scores(results,'counts'),multiple_product_moments=len(multi),multiple_product_scores=total_scores(multi,'counts'),global_merge_tp_losses=sum(r['global_merge_tp_loss'] for r in results),references_outside_complete_search_window=sum(not v for r in results for v in r['reference_fully_in_one_window']),baskets_enabled=False,model_changed=False,independent_evaluation=False,human_verified=False)
 (OUT/'report.json').write_text(json.dumps(dict(summary=summary,rows=results),indent=2))
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Held-product overlap diagnosis</title><style>body{font:17px system-ui;max-width:1100px;margin:30px auto}article{display:inline-block;vertical-align:top;width:520px}img{max-width:100%}</style><h1>Held-product overlap diagnosis</h1><p>Basket detection disabled. Yellow: provisional AI reference boxes. Green: frozen V4 predictions. Multiple-product misses shown first. These are existing related development/training moments, not independent evaluation. Premerge proposals already passed per-window model NMS; this only isolates the later global merge.</p><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>'+''.join(x[2] for x in sorted(cards,key=lambda x:(x[0],x[1]),reverse=True)))
 assert sha(MODEL)==plan['model_sha256'] and sha(LABELS)==plan['labels_sha256']
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
