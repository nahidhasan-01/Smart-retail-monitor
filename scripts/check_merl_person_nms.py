"""Explicit follow-up development adjustment after duplicate-body diagnosis."""
import json
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from train_merl_people import DATA,PANEL,OUT
from report_real_store_video_run import score,total_scores
DEST=ROOT/'outputs/experiments/merl_people_v1_nms045'

def main():
 if DEST.exists():raise ValueError('Refusing to overwrite follow-up comparison')
 DEST.mkdir();torch.set_num_threads(4);first=json.loads((OUT/'report.json').read_text());rows=[r for r in json.loads((DATA/'frames.json').read_text()) if r['split']=='check']
 # Inspecting candidate failures consumed these checks for development; do not call them independent.
 plan=dict(parent_experiment=str(OUT.relative_to(ROOT)),parent_passed=first['passes_criteria'],candidate=first['candidate'],candidate_sha256=first['candidate_sha256'],nms_iou=.45,confidence=.25,imgsz=640,reason='Original NMS0.7 retained a torso box inside an arm-inclusive full-person box in three single-shopper views. One standard tighter NMS setting, not a threshold sweep.',scope='Post-diagnosis development adjustment on already-seen subject checks; not independent validation.',criteria='Pooled and per-subject TP must not decrease versus baseline under same setting; pooled FP must not increase; TP or FP must improve. Supplemental empty-scene FP must not increase.')
 (DEST/'plan.json').write_text(json.dumps(plan,indent=2))
 # Additional raw frame100 inspections: subjects32 and33 have border body fragments, so are not negatives.
 supplemental=dict(reviewed_before_followup_inference=True,reviewer='Codex',human_verified=False,rows=[dict(subject='32',frame=100,status='excluded',reason='Border shoe/leg-only sliver; do not mark negative'),dict(subject='33',frame=100,status='excluded',reason='Disconnected border body fragments need separate visible-extent adjudication'),dict(subject='34',frame=100,status='reviewed_negative',image='negative_candidate_34.jpg',image_sha256=sha(PANEL/'negative_candidate_34.jpg'),boxes=[])])
 (DEST/'supplemental_review.json').write_text(json.dumps(supplemental,indent=2));results={};cards=[]
 for name,weights in [('baseline',ROOT/'yolo11n.pt'),('candidate',ROOT/first['candidate'])]:
  model=YOLO(str(weights));folder=DEST/name;folder.mkdir();scored=[]
  for r in rows:
   p=model.predict(str(PANEL/r['image']),classes=[0],conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0];pred=[(v[:4],v[4]) for v in p.boxes.data.tolist()];scored.append(dict(index=r['index'],subject=r['subject'],counts=score(r['boxes_xyxy'],pred),predictions=pred));im=p.plot()
   for a,b,c,d in r['boxes_xyxy']:cv2.rectangle(im,(a,b),(c,d),(0,220,255),2)
   cv2.imwrite(str(folder/f"{r['index']:02}.jpg"),im)
  empty=model.predict(str(PANEL/'negative_candidate_34.jpg'),classes=[0],conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0]
  cv2.imwrite(str(folder/'empty.jpg'),empty.plot());results[name]=dict(summary=total_scores(scored,'counts'),by_subject={g:total_scores([r for r in scored if r['subject']==g],'counts') for g in ['32','33','34']},supplemental_negative_fp=len(empty.boxes),rows=scored)
 b=results['baseline'];c=results['candidate'];passed=c['summary']['tp']>=b['summary']['tp'] and c['summary']['fp']<=b['summary']['fp'] and (c['summary']['tp']>b['summary']['tp'] or c['summary']['fp']<b['summary']['fp']) and all(c['by_subject'][g]['tp']>=b['by_subject'][g]['tp'] for g in b['by_subject']) and c['supplemental_negative_fp']<=b['supplemental_negative_fp']
 report=dict(results=results,passes_development_gate=passed,independent_evaluation=False,human_verified=False,default_changed=False,candidate=first['candidate'],candidate_sha256=sha(ROOT/first['candidate']))
 (DEST/'report.json').write_text(json.dumps(report,indent=2));cards=''.join(f'<article><h2>Subject {r["subject"]}, frame {r["frame"]}</h2><img src="baseline/{r["index"]:02}.jpg"><img src="candidate/{r["index"]:02}.jpg"></article>' for r in rows)
 (DEST/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL person duplicate suppression follow-up</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}img{max-width:48%}</style><h1>Development follow-up: NMS 0.45</h1><p>Baseline left, candidate right. Original NMS0.7 run failed duplicate-box gate. This is a post-diagnosis development adjustment; no independent accuracy claim. Yellow: provisional AI targets.</p><pre>'+json.dumps({k:dict(summary=v['summary'],negative_fp=v['supplemental_negative_fp']) for k,v in results.items()},indent=2)+'</pre>'+cards+'<h2>Supplemental empty scene</h2><img src="baseline/empty.jpg"><img src="candidate/empty.jpg">')
 print(json.dumps(dict(baseline=b['summary'],candidate=c['summary'],empty_baseline=b['supplemental_negative_fp'],empty_candidate=c['supplemental_negative_fp'],passes=passed)),flush=True)
if __name__=='__main__':main()
