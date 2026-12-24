"""Fixed-weight full-frame/detail comparison clips; no inferred tracks or actions."""
import csv,json
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_tiled_inference import predict_detail,SETTINGS
from evaluate_merl_tiles_v1 import OUT,REVIEW,WEIGHT

def draw(im,rows,title,frame):
 im=im.copy()
 for r in rows:
  a,b,c,d=map(round,r['box']);color=(255,180,30) if r['class_id']==0 else (40,240,80);kind='hand' if r['class_id']==0 else 'product';cv2.rectangle(im,(a,b),(c,d),color,2);cv2.putText(im,f'{kind} {r["confidence"]:.2f}',(a,max(110,b-4)),0,.4,color,1)
 cv2.rectangle(im,(0,0),(919,94),(20,20,20),-1)
 for y,text in [(21,f'{title} | raw frame{frame}'),(43,'Blue hand / green handled product | same fixed model'),(65,'Contact, release, ownership and actions: NOT INFERRED'),(86,'Experimental comparison only; defaults unchanged')]:cv2.putText(im,text,(10,y),0,.46,(0,220,255),1)
 return im

def main():
 if (OUT/'clips').exists():raise ValueError('Refuse overwrite video output')
 report=json.loads((OUT/'report.json').read_text());study=json.loads((OUT/'plan.json').read_text())
 if sha(WEIGHT)!=study['weight_sha256']:raise ValueError('Weight changed')
 windows=json.loads((REVIEW/'samples.json').read_text())['context_windows'];(OUT/'clips').mkdir();torch.set_num_threads(4);model=YOLO(str(WEIGHT));plan=dict(settings=SETTINGS,weight_sha256=sha(WEIGHT),algorithm_sha256=sha(ROOT/'scripts/merl_tiled_inference.py'),renderer_sha256=sha(Path(__file__)),windows=windows,source_hashes={r['source']:sha(ROOT/r['source']) for r in windows},scope='Raw decoded frames, diagnostic sequence only. Check scoring uses frozen JPEG review frames; raw-frame predictions can differ slightly from JPEG predictions. No dense tracking or contact truth.')
 (OUT/'render_plan.json').write_text(json.dumps(plan,indent=2));results=[]
 for w in windows:
  cap=cv2.VideoCapture(str(ROOT/w['source']));path=OUT/'clips'/f'{w["subject"]}_comparison.mp4';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(1840,680));f=0;n=0;export=[];suppressed=0;edges=0
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open video')
  while f<=w['end_frame']:
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f>=w['start_frame']:
    detail=predict_detail(model,im);pair=cv2.hconcat([draw(im,detail['full'],'FULL FRAME BASELINE',f),draw(im,detail['candidate'],'FULL + DETAIL CROP CANDIDATE',f)]);writer.write(pair);n+=1;suppressed+=len(detail['merge_suppressed']);edges+=len(detail['edge_rejected'])
    for mode in ('full','candidate'):
     for r in detail[mode]:a,b,c,d=r['box'];export.append(dict(mode=mode,frame=f,kind='visible_hand' if r['class_id']==0 else 'handled_product',confidence=r['confidence'],x1=a,y1=b,x2=c,y2=d,origin=r['origin']))
    if f==(w['start_frame']+w['end_frame'])//2:cv2.imwrite(str(OUT/f'{w["subject"]}_preview.jpg'),pair)
   f+=1
  cap.release();writer.release();check=cv2.VideoCapture(str(path));decoded=0
  while True:
   ok,im=check.read()
   if not ok:break
   if im.shape!=(680,1840,3):raise ValueError('Wrong output dimensions')
   decoded+=1
  check.release()
  if decoded!=n or n!=w['end_frame']-w['start_frame']+1:raise ValueError('Incomplete comparison')
  with (OUT/f'{w["subject"]}_detections.csv').open('w',newline='') as stream:
   fields=['mode','frame','kind','confidence','x1','y1','x2','y2','origin'];writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(export)
  results.append(dict(subject=w['subject'],file=str(path.relative_to(OUT)),source=w['source'],start_frame=w['start_frame'],end_frame=w['end_frame'],verified_frames=n,exported_observations=len(export),merge_suppressed=suppressed,edge_rejected=edges));print(w['subject'],n,'verified frames',flush=True)
 (OUT/'render_report.json').write_text(json.dumps(dict(status='passed',videos=results,verified_comparison_frames=sum(r['verified_frames'] for r in results),default_changed=False),indent=2))
if __name__=='__main__':main()
