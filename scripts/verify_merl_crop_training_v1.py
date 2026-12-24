"""Replay dataset provenance, metrics and exported diagnostic checks."""
import json,cv2,math
from pathlib import Path
from run_real_store_videos import ROOT,sha
from merl_crop_training_v1 import DATA,OUT,BASE,crop_labels
from evaluate_merl_crop_training_v1 import LABEL,RESULT,CHECKPOINT
from report_real_store_video_run import score,total_scores
from finalize_merl_fullframe_v1 import matched_indices

def verify():
 plan=json.loads((OUT/'plan.json').read_text());ep=json.loads((OUT/'evaluation_plan.json').read_text());report=json.loads((OUT/'report.json').read_text());manifest=json.loads((DATA/'manifest.json').read_text());parents=json.loads((ROOT/'data/retail/merl_fullframe_v2/frames.json').read_text())['train'];lookup={(r['subject'],r['frame']):r for r in parents}
 assert sha(DATA/'manifest.json')==plan['manifest_sha256'] and sha(BASE)==plan['baseline_sha256'] and sha(CHECKPOINT)==report['weight_sha256']
 assert sha(ROOT/'scripts/merl_crop_training_v1.py')==plan['runner_sha256']
 assert sha(ROOT/'scripts/evaluate_merl_crop_training_v1.py')==ep['runner_sha256']
 assert sha(ROOT/'scripts/merl_tiled_inference.py')==ep['inference_sha256'] and sha(LABEL)==ep['labels_sha256']==report['labels_sha256']
 source_hashes={};negative=0
 for r in manifest['rows']:
  for key in ('image','label'):assert sha(ROOT/r[key])==r[key+'_sha256']
  parent=lookup[(r['subject'],r['frame'])];assert parent['joint_complete'];assert sha(ROOT/r['parent'])==r['parent_sha256'];source_hashes[r['source']]=r['source_sha256']
  labels=crop_labels(parent,r['window']);assert labels is not None
  assert [(c,list(b)) for c,b in labels]==[(c,list(b)) for c,b in r['labels']]
  x,y,z,t=r['window'];im=cv2.imread(str(ROOT/r['image']));assert im.shape[:2]==(t-y,z-x)
  lines=(ROOT/r['label']).read_text().splitlines();assert len(lines)==len(labels)
  for line,(cls,(a,b,c,d)) in zip(lines,labels):
   vals=list(map(float,line.split()));expected=[cls,(a+c)/2/(z-x),(b+d)/2/(t-y),(c-a)/(z-x),(d-b)/(t-y)];assert max(abs(v-e) for v,e in zip(vals,expected))<1e-8
  negative+=not labels
 new=json.loads(LABEL.read_text())['rows'];old=json.loads((ROOT/'scripts/annotations/merl_tile_review_v1.json').read_text())['rows'];truth={(cohort,r['subject'],r['frame']):r for cohort,rows in [('new_check',new),('prior_development',old)] for r in rows}
 assert not {r['subject'] for r in new}&{r['subject'] for r in parents}
 assert {r['subject'] for r in parents}.isdisjoint({str(s) for s in range(35,42)})
 # Independently replay every metric, with the same fixed matching threshold.
 small={cohort:{mode:dict(matched=0,targets=0) for mode in ('original_full','original_tiles','crop_trained_full','crop_trained_tiles')} for cohort in ('new_check','prior_development')}
 for r in report['rows']:
  gt=truth[(r['cohort'],r['subject'],r['frame'])]
  for model in ('original','crop_trained'):
   for method,key in [('full','full'),('tiles','candidate')]:
    mode=model+'_'+method;pred=r['details'][model][key];counts={}
    for cls,kind,flag in [(0,'hands','hand_complete'),(1,'products','product_complete')]:
     if gt[flag]:counts[kind]=score(gt[kind],[(p['box'],p['confidence']) for p in pred if p['class_id']==cls])
    assert counts==r['counts'][mode]
    if gt['product_complete']:
     boxes=gt['products'];indices={i for i,(a,b,c,d) in enumerate(boxes) if (c-a)*(d-b)<=1600};matches=matched_indices(boxes,[(p['box'],p['confidence']) for p in pred if p['class_id']==1]);small[r['cohort']][mode]['targets']+=len(indices);small[r['cohort']][mode]['matched']+=len(indices&set(matches))
 for cohort,modes in report['summary'].items():
  for mode,kinds in modes.items():
   for kind,metrics in kinds.items():assert metrics==total_scores([dict(v=r['counts'][mode][kind]) for r in report['rows'] if r['cohort']==cohort and kind in r['counts'][mode]],'v')
 # Replay the previous experiment's identical baseline cohort as an additional guard.
 expected={'original_full':{'hands':(10,4,5),'products':(9,3,9)},'original_tiles':{'hands':(9,6,6),'products':(9,7,9)}}
 for mode,kinds in expected.items():
  for kind,counts in kinds.items():assert tuple(report['summary']['prior_development'][mode][kind][k] for k in ('tp','fp','fn'))==counts
 # Verify sequential raw extraction matches reviewed JPEGs exactly.
 for source in {r['source'] for r in new}:
  wanted={r['frame']:r for r in new if r['source']==source};cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read();assert ok
   if f in wanted:
    ok,encoded=cv2.imencode('.jpg',im);assert ok and encoded.tobytes()==(ROOT/wanted[f]['image_path']).read_bytes()
   f+=1
  cap.release();source_hashes[source]=wanted[next(iter(wanted))]['source_sha256']
 for p,digest in source_hashes.items():assert sha(ROOT/p)==digest
 clipframes=0
 for s,(lo,hi) in ep['fixed_video_windows'].items():
  cap=cv2.VideoCapture(str(RESULT/f'{s}_comparison.mp4'));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   assert im.shape[:2]==(680,1840);n+=1
  cap.release();assert n==hi-lo+1;clipframes+=n
  rows=json.loads((RESULT/f'{s}_detections.json').read_text());assert len(rows)==2*n
  assert {(r['frame'],r['mode']) for r in rows}=={(f,m) for f in range(lo,hi+1) for m in ('original','crop_trained')}
  for r in rows:
   for p in r['predictions']:
    a,b,c,d=p['box'];assert all(math.isfinite(v) for v in [a,b,c,d,p['confidence']]);assert 0<=a<c<=920 and 0<=b<d<=680 and p['class_id'] in (0,1)
 assert 'OK' in (OUT/'tests.log').read_text()
 result=dict(status='passed',training_images=len(manifest['rows']),negative_training_images=negative,new_check_images=len(new),compared_images=len(report['rows']),verified_clip_frames=clipframes,small_product_matches=small,default_changed=False,scope='Structural/provenance/metric verification, not human certification of AI boxes or detector accuracy.')
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':verify()
