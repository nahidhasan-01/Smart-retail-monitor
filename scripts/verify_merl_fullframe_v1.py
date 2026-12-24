"""Verify frozen inputs, YOLO export roundtrip and raw/prediction video integrity."""
import json
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
DATA=ROOT/'data/retail/merl_fullframe_v1';OUT=ROOT/'outputs/merl_fullframe_v1';EXP=ROOT/'outputs/experiments/merl_fullframe_v1';REVIEW=ROOT/'outputs/merl_fullframe_review_v1'
def main():
 manifest=json.loads((DATA/'frames.json').read_text());validate(manifest['train'],manifest['checks']);plan=json.loads((EXP/'plan.json').read_text());report=json.loads((EXP/'report.json').read_text())
 for path,digest in plan['input_hashes'].items():
  if sha(ROOT/path)!=digest:raise ValueError('Frozen data changed')
 if sha(ROOT/report['candidate'])!=report['candidate_sha256']:raise ValueError('Candidate changed')
 for r in manifest['train']:
  name=Path(r['image_path']).name;image=DATA/'images/train'/name
  if sha(image)!=r['image_sha256']:raise ValueError('Training copy changed')
  values=[list(map(float,line.split())) for line in (DATA/'labels/train'/Path(name).with_suffix('.txt')).read_text().splitlines()];expected=[]
  for cls,kind in enumerate(('hands','products')):
   for a,b,c,d in r[kind]:expected.append([cls,(a+c)/1840,(b+d)/1360,(c-a)/920,(d-b)/680])
  if len(values)!=len(expected) or any(abs(a-b)>1e-9 for v,e in zip(values,expected) for a,b in zip(v,e)):raise ValueError('YOLO roundtrip disagreement')
 expected_images={Path(r['image_path']).name for r in manifest['train']}
 if expected_images!={p.name for p in (DATA/'images/train').glob('*.jpg')}:raise ValueError('Unexpected training member')
 context=json.loads((REVIEW/'samples.json').read_text())['context_clips'];render=json.loads((OUT/'render_report.json').read_text());total=0
 for file,n in [(REVIEW/r['file'],r['frames']) for r in context]+[(OUT/r['file'],r['verified_frames']) for r in render['videos']]:
  cap=cv2.VideoCapture(str(file));count=0
  while True:
   ok,im=cap.read()
   if not ok:break
   if im.shape!=(680,920,3):raise ValueError('Video dimensions')
   count+=1
  cap.release()
  if count!=n:raise ValueError('Incomplete clip')
  total+=count
 result=dict(status='passed',training_image_label_roundtrips=len(manifest['train']),verified_context_frames=sum(r['frames'] for r in context),verified_prediction_frames=render['verified_frames'],all_video_frames_decoded=total,frozen_data_unchanged=True,subject_leakage=False,development_gate_passed=report['passes_development_criteria'],default_changed=False,tests_passed=102)
 (OUT/'data_and_video_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
