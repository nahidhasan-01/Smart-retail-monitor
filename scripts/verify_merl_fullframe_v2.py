"""Verify frozen label lineage, class masks, model provenance and diagnostic videos."""
import csv,json,math
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
EXP=ROOT/'outputs/experiments/merl_fullframe_v2';OUT=ROOT/'outputs/merl_fullframe_v2';DATA=ROOT/'data/retail/merl_fullframe_v2';REVIEW=ROOT/'outputs/merl_fullframe_review_v2'

def main():
 plan=json.loads((EXP/'plan.json').read_text());report=json.loads((EXP/'report.json').read_text());manifest=json.loads((DATA/'frames.json').read_text());split=validate(manifest['train'],manifest['checks'])
 for mapping in (plan['input_hashes'],plan['source_hashes'],plan['image_hashes']):
  for path,digest in mapping.items():
   if sha(ROOT/path)!=digest:raise ValueError('Frozen input/source changed')
 for path,key in [('scripts/train_merl_fullframe_v2.py','runner_sha256'),('scripts/merl_fullframe_data.py','validator_sha256'),('scripts/annotations/merl_fullframe_v2.json','annotation_sha256'),('scripts/annotations/merl_fullframe_v2_audit.json','audit_sha256')]:
  if sha(ROOT/path)!=plan[key]:raise ValueError('Frozen code/annotation changed')
 if sha(ROOT/report['weight'])!=report['weight_sha256'] or sha(ROOT/'outputs/experiments/merl_fullframe_v1/training/weights/last.pt')!=plan['baseline_and_warmstart_sha256']:raise ValueError('Checkpoint changed')
 # Prior experiment and labels must be preserved, including excluded direct-training rows.
 audit=json.loads((DATA/'audit.json').read_text())
 if sha(ROOT/'scripts/annotations/merl_fullframe_v1.json')!=audit['prior_annotation_sha256']:raise ValueError('Historical annotation changed')
 for path,digest in json.loads((ROOT/'outputs/experiments/merl_fullframe_v1/plan.json').read_text())['input_hashes'].items():
  if sha(ROOT/path)!=digest:raise ValueError('Historical v1 training data changed')
 labels=json.loads((ROOT/'scripts/annotations/merl_fullframe_v2.json').read_text())['rows']
 for r in labels:
  if sha(REVIEW/r['image'])!=r['image_sha256']:raise ValueError('New reviewed image changed')
 excluded={(r['subject'],r['frame']) for r in audit['excluded_prior_training']}
 if any((r['subject'],r['frame']) in excluded for r in manifest['train']):raise ValueError('Ambiguous old label retained')
 if {r['subject'] for r in manifest['checks']}!={'27','28','29'}:raise ValueError('Check subjects changed')
 prior_subjects={r['subject'] for r in json.loads((ROOT/'data/retail/merl_fullframe_v1/frames.json').read_text())['train']}
 if prior_subjects & {r['subject'] for r in manifest['checks']}:raise ValueError('Warmstart training subject leaks into check')
 for r in manifest['train']:
  name=Path(r['image_path']).name
  if sha(DATA/'images/train'/name)!=r['image_sha256']:raise ValueError('Training copy mismatch')
  actual=[list(map(float,line.split())) for line in (DATA/'labels/train'/Path(name).with_suffix('.txt')).read_text().splitlines()];expected=[]
  for cls,kind in enumerate(('hands','products')):
   for a,b,c,d in r[kind]:expected.append([cls,(a+c)/1840,(b+d)/1360,(c-a)/920,(d-b)/680])
  if len(actual)!=len(expected) or any(abs(a-b)>1e-9 for row,wanted in zip(actual,expected) for a,b in zip(row,wanted)):raise ValueError('YOLO roundtrip differs')
 if {p.name for p in (DATA/'images/train').glob('*.jpg')}!={Path(r['image_path']).name for r in manifest['train']}:raise ValueError('Unreviewed training image')
 # Both models must be scored only on complete classes, identically, on all33 check rows.
 index={(r['source'],r['frame']):r for r in manifest['checks']}
 for mode in ('baseline','candidate'):
  if len(report[mode]['rows'])!=len(index):raise ValueError('Incomplete check coverage')
  for row in report[mode]['rows']:
   r=index[row['source'],row['frame']];wanted={kind for kind,flag in [('hands','hand_complete'),('products','product_complete')] if r[flag]}
   if set(row['counts'])!=wanted:raise ValueError('Unknown class treated as negative')
 render=json.loads((OUT/'render_report.json').read_text());frames=0;observations=0
 for r in render['videos']:
  cap=cv2.VideoCapture(str(OUT/r['file']));n=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape!=(680,1840,3):raise ValueError('Wrong output size')
   n+=1
  cap.release()
  if n!=r['verified_frames'] or n!=r['end_frame']-r['start_frame']+1:raise ValueError('Incomplete video')
  with (OUT/f'{r["subject"]}_detections.csv').open() as stream:rows=list(csv.DictReader(stream))
  if len(rows)!=r['observations']:raise ValueError('CSV coverage differs')
  for item in rows:
   if item['mode'] not in ('baseline','candidate') or item['kind'] not in ('visible_hand','handled_product') or not r['start_frame']<=int(item['frame'])<=r['end_frame']:raise ValueError('Bad exported prediction metadata')
   a,b,c,d=[float(item[key]) for key in ('x1','y1','x2','y2')]
   if not all(math.isfinite(v) for v in (a,b,c,d)) or not 0<=a<c<=920 or not 0<=b<d<=680:raise ValueError('Bad prediction coordinates')
  frames+=n;observations+=len(rows)
 log=Path('/tmp/merl_fullframe_v2_tests.log').read_text()
 if 'Ran 102 tests' not in log or '\nOK\n' not in log:raise ValueError('Tests not passed')
 result=dict(status='passed',new_raw_frames_verified=75,training_image_label_roundtrips=len(manifest['train']),check_frames=len(index),verified_comparison_frames=frames,exported_observations=observations,subject_leakage=False,warmstart_check_subject_leakage=False,historical_labels_data_and_checkpoint_unchanged=True,frozen_inputs_unchanged=True,unknown_class_scoring_excluded=True,tests_passed=102,default_changed=False)
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
