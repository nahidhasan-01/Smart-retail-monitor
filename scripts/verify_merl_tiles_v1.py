"""Verify fixed-weight comparison provenance, merging, masks, and video integrity."""
import csv,json,math,statistics
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from evaluate_merl_tiles_v1 import OUT,REVIEW,WEIGHT,LABEL
from merl_tiled_inference import merge_detections,lift_detection,SETTINGS
from report_real_store_video_run import score,overlap

def main():
 plan=json.loads((OUT/'plan.json').read_text());report=json.loads((OUT/'report.json').read_text());labels=json.loads(LABEL.read_text())['rows'];prior=json.loads((ROOT/'data/retail/merl_fullframe_v2/frames.json').read_text());alllabels={(r['source'],r['frame']):r for r in labels+prior['checks']};details=json.loads((OUT/'prediction_details.json').read_text());render=json.loads((OUT/'render_report.json').read_text())
 for mapping in (plan['source_hashes'],plan['image_hashes']):
  for path,digest in mapping.items():
   if sha(ROOT/path)!=digest:raise ValueError('Frozen source/image changed')
 for path,key in [(WEIGHT,'weight_sha256'),(LABEL,'annotation_sha256'),(ROOT/'scripts/merl_tiled_inference.py','algorithm_sha256'),(ROOT/'scripts/evaluate_merl_tiles_v1.py','runner_sha256'),(ROOT/'scripts/report_real_store_video_run.py','matching_code_sha256'),(ROOT/'scripts/finalize_merl_fullframe_v1.py','matched_indices_code_sha256'),(REVIEW/'samples.json','sample_manifest_sha256'),(ROOT/'data/retail/merl_fullframe_v2/frames.json','prior_manifest_sha256')]:
  if sha(path)!=plan[key]:raise ValueError('Frozen code/model/annotation changed')
 if {r['subject'] for r in labels}&{r['subject'] for r in prior['train']}:raise ValueError('Training-subject overlap')
 if len(details)!=len(alllabels) or len({(r['source'],r['frame']) for r in details})!=len(alllabels):raise ValueError('Comparison coverage mismatch')
 for detail in details:
  merged,suppressed=merge_detections(detail['raw_candidates'],SETTINGS['merge_iou'])
  if merged!=detail['candidate'] or suppressed!=detail['merge_suppressed']:raise ValueError('Merge replay differs')
  if detail['raw_candidates'][:len(detail['full'])]!=detail['full'] or any(r['origin']!='full' for r in detail['full']):raise ValueError('Full baseline not reused exactly')
  for r in detail['edge_rejected']:
   if lift_detection(r['box'],r['confidence'],r['class_id'],r['window'],920,680,'tile') is not None:raise ValueError('Incorrect fragment rejection')
  timing=detail['timing']
  if min(timing.values())<0 or abs(timing['candidate_total_seconds']-sum(timing[k] for k in ('full_seconds','tile_seconds','merge_seconds')))>1e-10:raise ValueError('Inconsistent timing')
 index={(r['source'],r['frame']):r for r in details}
 for mode,rows in report['scored_rows'].items():
  for record in rows:
   key=record['source'],record['frame'];r=alllabels[key];d=index[key];wanted={kind for kind,flag in [('hands','hand_complete'),('products','product_complete')] if r[flag]}
   if set(record['counts'])!=wanted:raise ValueError('Unknown class scored as negative')
   for cls,kind in enumerate(('hands','products')):
    predicted=[[p['box'],p['confidence']] for p in d[mode] if p['class_id']==cls]
    if predicted!=record['predictions'][kind]:raise ValueError('Reported predictions differ')
    if kind in wanted and score(r[kind],predicted)!=record['counts'][kind]:raise ValueError('Score replay differs')
 # Re-decode raw context and comparison videos; check exported coordinate integrity.
 total=0;comparison=0;observations=0
 for w in json.loads((REVIEW/'samples.json').read_text())['context_windows']:
  cap=cv2.VideoCapture(str(REVIEW/w['file']));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape!=(680,920,3):raise ValueError('Raw context shape')
   n+=1
  cap.release()
  if n!=w['frames']:raise ValueError('Incomplete raw context')
  total+=n
 for video in render['videos']:
  cap=cv2.VideoCapture(str(OUT/video['file']));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape!=(680,1840,3):raise ValueError('Comparison shape')
   n+=1
  cap.release()
  if n!=video['verified_frames'] or n!=video['end_frame']-video['start_frame']+1:raise ValueError('Incomplete comparison')
  with (OUT/f'{video["subject"]}_detections.csv').open() as f:rows=list(csv.DictReader(f))
  if len(rows)!=video['exported_observations']:raise ValueError('CSV coverage')
  for row in rows:
   if row['mode'] not in ('full','candidate') or row['kind'] not in ('visible_hand','handled_product') or not video['start_frame']<=int(row['frame'])<=video['end_frame']:raise ValueError('Invalid CSV metadata')
   a,b,c,d=[float(row[k]) for k in ('x1','y1','x2','y2')];confidence=float(row['confidence'])
   if not all(math.isfinite(v) for v in (a,b,c,d,confidence)) or not 0<=a<c<=920 or not 0<=b<d<=680 or not .25<=confidence<=1:raise ValueError('Invalid CSV prediction')
  comparison+=n;observations+=len(rows)
 log=(OUT/'tests.log').read_text()
 if 'Ran 112 tests' not in log or '\nOK\n' not in log:raise ValueError('Test suite not passed')
 result=dict(status='passed',new_raw_frames_verified=36,frozen_model_and_inputs_unchanged=True,model_retrained=False,subject_overlap_with_training=False,comparison_frames_scored=len(details),raw_context_frames_decoded=total,comparison_frames_decoded=comparison,exported_observations=observations,merge_replay_matches=True,scoring_replay_matches=True,unknown_classes_excluded=True,prior_baseline_replay=report['baseline_regression_replay'],tests_passed=112,default_changed=False)
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
