"""Freeze and compare fixed-weight full-frame inference with high-detail tiles."""
import json,statistics
from collections import defaultdict
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
from merl_tiled_inference import predict_detail,SETTINGS,tile_windows
from report_real_store_video_run import score,total_scores
from finalize_merl_fullframe_v1 import matched_indices
OUT=ROOT/'outputs/merl_tiles_v1';REVIEW=ROOT/'outputs/merl_tile_review_v1'
LABEL=ROOT/'scripts/annotations/merl_tile_review_v1.json'
WEIGHT=ROOT/'outputs/experiments/merl_fullframe_v2/training/weights/last.pt'

def summarize(rows):
 results={}
 for kind in ('hands','products'):
  selected=[dict(counts=r['counts'][kind]) for r in rows if kind in r['counts']]
  v=total_scores(selected,'counts');v['f1']=2*v['precision']*v['recall']/max(1e-12,v['precision']+v['recall']);results[kind]=v
 results['small_products']=dict(targets=sum(r['small_products']['targets'] for r in rows),matched=sum(r['small_products']['matched'] for r in rows))
 results['negative_frames']={kind:dict(frames=sum(kind in r['counts'] and r['counts'][kind]['tp']+r['counts'][kind]['fn']==0 for r in rows),false_detections=sum(r['counts'][kind]['fp'] for r in rows if kind in r['counts'] and r['counts'][kind]['tp']+r['counts'][kind]['fn']==0)) for kind in ('hands','products')}
 return results

def main():
 if OUT.exists():raise ValueError('Refusing overwrite tiled experiment')
 labels=json.loads(LABEL.read_text())['rows'];manifest=json.loads((ROOT/'data/retail/merl_fullframe_v2/frames.json').read_text());validate(manifest['train'],labels)
 prior=manifest['checks'];rows=[dict(r,cohort='new_check') for r in labels]+[dict(r,cohort='prior_development_regression') for r in prior];OUT.mkdir();(OUT/'full').mkdir();(OUT/'candidate').mkdir();(REVIEW/'annotated').mkdir();torch.set_num_threads(4)
 parent=json.loads((ROOT/'outputs/experiments/merl_fullframe_v2/report.json').read_text())
 if sha(WEIGHT)!=parent['weight_sha256']:raise ValueError('Wrong checkpoint')
 plan=dict(settings=SETTINGS,windows=tile_windows(920,680),weight_sha256=sha(WEIGHT),algorithm_sha256=sha(ROOT/'scripts/merl_tiled_inference.py'),runner_sha256=sha(Path(__file__)),matching_code_sha256=sha(ROOT/'scripts/report_real_store_video_run.py'),matched_indices_code_sha256=sha(ROOT/'scripts/finalize_merl_fullframe_v1.py'),annotation_sha256=sha(LABEL),sample_manifest_sha256=sha(REVIEW/'samples.json'),prior_manifest_sha256=sha(ROOT/'data/retail/merl_fullframe_v2/frames.json'),image_hashes={r['image_path']:r['image_sha256'] for r in rows},source_hashes={r['source']:r['source_sha256'] for r in rows},model_training_subjects=manifest['split']['training_subjects'],new_check_subjects=sorted({r['subject'] for r in labels}),criteria='On new check: strictly increase small-product matched targets; total product TP and hand TP must not decrease; product FP and hand FP must not increase. Also do not decrease TP or increase FP for either class on prior development regression. Relative inference gate only; no automatic default promotion.',timing='CPU4 threads, two unscored warmup calls (full then512 crop). Full pass reused exactly for baseline and candidate. Candidate timing includes full+four tiles+merging; excludes image IO/plotting. Environment-specific sequential timing, not a realtime guarantee.',scope='36 new AI-reviewed raw frames from subjects23/30/31, all whole subjects excluded from joint training. Additional33 previously used development frames as regression only. Adjacent enriched frames correlated; no human/independent final accuracy. No retraining, new model selection, physical contact, ownership or events.')
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
 # Verify all new reviewed frame provenance before inference.
 groups=defaultdict(dict)
 for r in labels:groups[r['source']][r['frame']]=r
 for source,wanted in groups.items():
  if sha(ROOT/source)!=plan['source_hashes'][source]:raise ValueError('Changed source')
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early raw end')
   if f in wanted:
    r=wanted[f];ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(ROOT/r['image_path']).read_bytes():raise ValueError('Raw sample mismatch')
   f+=1
  cap.release()
 for r in rows:
  if sha(ROOT/r['image_path'])!=r['image_sha256']:raise ValueError('Image changed')
 model=YOLO(str(WEIGHT))
 if model.names!={0:'visible_hand',1:'handled_product'}:raise ValueError('Wrong class mapping')
 warm=cv2.imread(str(ROOT/rows[0]['image_path']))
 for im in (warm,warm[:512,:512]):model.predict(im,conf=.25,iou=.45,imgsz=960,device='cpu',verbose=False)
 records={'full':[],'candidate':[]};details=[]
 for r in rows:
  im=cv2.imread(str(ROOT/r['image_path']));detail=predict_detail(model,im);details.append(dict(subject=r['subject'],source=r['source'],frame=r['frame'],cohort=r['cohort'],**detail))
  for mode in ('full','candidate'):
   pred={kind:[(p['box'],p['confidence']) for p in detail[mode] if p['class_id']==cls] for cls,kind in enumerate(('hands','products'))};counts={};small=dict(targets=0,matched=0)
   for kind,flag in [('hands','hand_complete'),('products','product_complete')]:
    if r[flag]:
     counts[kind]=score(r[kind],pred[kind])
     if kind=='products':
      matches=matched_indices(r[kind],pred[kind])
      for index,(a,b,c,d) in enumerate(r[kind]):
       if (c-a)*(d-b)<=1600:small['targets']+=1;small['matched']+=index in matches
   records[mode].append(dict(subject=r['subject'],source=r['source'],frame=r['frame'],cohort=r['cohort'],counts=counts,small_products=small,predictions=pred))
   pic=im.copy()
   for cls,kind in enumerate(('hands','products')):
    color=(255,180,30) if cls==0 else (40,240,80)
    for box,confidence in pred[kind]:
     a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),color,2);cv2.putText(pic,f'{kind} {confidence:.2f}',(a,max(110,b-4)),0,.4,color,1)
    if r['hand_complete' if kind=='hands' else 'product_complete']:
     for box in r[kind]:a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),(0,220,255),1)
   cv2.rectangle(pic,(0,0),(919,72),(20,20,20),-1)
   for y,text in [(21,f'{mode.upper()} | S{r["subject"]} f{r["frame"]} | AI reference yellow'),(43,f'Scored classes {list(counts)} | {r["cohort"]}'),(65,'Fixed V2 weights; no contact/action/ownership inference')]:cv2.putText(pic,text,(10,y),0,.46,(0,220,255),1)
   cv2.imwrite(str(OUT/mode/f'{r["subject"]}_{r["frame"]:06}.jpg'),pic)
  if r['cohort']=='new_check':
   pic=im.copy()
   for kind,color in [('hands',(255,180,30)),('products',(40,240,80))]:
    for box in r[kind]:a,b,c,d=map(round,box);cv2.rectangle(pic,(a,b),(c,d),color,2)
   cv2.rectangle(pic,(0,0),(919,51),(20,20,20),-1)
   for y,text in [(21,f'AI LABELS only | S{r["subject"]} f{r["frame"]}'),(43,f'Hands complete {r["hand_complete"]}; products complete {r["product_complete"]}')]:cv2.putText(pic,text,(10,y),0,.48,(0,220,255),1)
   cv2.imwrite(str(REVIEW/'annotated'/Path(r['image']).name),pic)
 # Exact class-count baseline replay against preserved V2 development result.
 old={(r['source'],r['frame']):r['counts'] for r in parent['candidate']['rows']}
 for r in records['full']:
  if r['cohort']=='prior_development_regression' and r['counts']!=old[r['source'],r['frame']]:raise ValueError('Prior full-frame baseline replay changed')
 results={mode:{cohort:summarize([r for r in rows if r['cohort']==cohort]) for cohort in ('new_check','prior_development_regression')} for mode,rows in records.items()}
 b=results['full']['new_check'];c=results['candidate']['new_check'];passed=c['small_products']['matched']>b['small_products']['matched'] and all(c[k]['tp']>=b[k]['tp'] and c[k]['fp']<=b[k]['fp'] for k in ('hands','products'))
 rb=results['full']['prior_development_regression'];rc=results['candidate']['prior_development_regression'];passed &= all(rc[k]['tp']>=rb[k]['tp'] and rc[k]['fp']<=rb[k]['fp'] for k in ('hands','products'))
 timing={key:dict(median_seconds=statistics.median(r['timing'][key] for r in details),mean_seconds=statistics.mean(r['timing'][key] for r in details)) for key in ('full_seconds','tile_seconds','merge_seconds','candidate_total_seconds')}
 latency_ratio=timing['candidate_total_seconds']['median_seconds']/timing['full_seconds']['median_seconds']
 for mapping in (plan['image_hashes'],plan['source_hashes']):
  for path,digest in mapping.items():
   if sha(ROOT/path)!=digest:raise ValueError('Frozen input changed')
 if sha(WEIGHT)!=plan['weight_sha256'] or sha(LABEL)!=plan['annotation_sha256']:raise ValueError('Weights/labels changed')
 result=dict(status='complete',results=results,passes_relative_development_gate=bool(passed),timing=timing,median_latency_ratio=latency_ratio,raw_candidate_observations=sum(len(r['raw_candidates']) for r in details),edge_rejections=sum(len(r['edge_rejected']) for r in details),merged_duplicate_observations=sum(len(r['merge_suppressed']) for r in details),scored_rows=records,raw_new_frames_verified=len(labels),baseline_regression_replay='exact class counts match frozen V2 result',default_changed=False,retrained=False,human_verified=False,independent_evaluation=False)
 (OUT/'report.json').write_text(json.dumps(result,indent=2));(OUT/'prediction_details.json').write_text(json.dumps(details));print(json.dumps({k:v for k,v in result.items() if k!='scored_rows'},indent=2),flush=True)
if __name__=='__main__':main()
