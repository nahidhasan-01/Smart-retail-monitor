"""Prepare joint training and class-specific frozen development checks."""
import json,shutil
from pathlib import Path
from collections import defaultdict
import cv2,yaml
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
REVIEW=ROOT/'outputs/merl_fullframe_review_v1'
DATA=ROOT/'data/retail/merl_fullframe_v1'
LABEL=ROOT/'scripts/annotations/merl_fullframe_v1.json'

def main():
 if DATA.exists():raise ValueError('Refuse overwrite dataset')
 labels=json.loads(LABEL.read_text());train=[dict(r,image_path=str((REVIEW/r['image']).relative_to(ROOT))) for r in labels['rows'] if r['joint_complete']]
 pilot=json.loads((ROOT/'scripts/annotations/merl_contact_pilot_v1.json').read_text());checks=[]
 for r in pilot['rows']:
  # Prior subject32 pilot row moves to CHECK in this new experiment; no subject32 training input.
  if not (r['hand_annotation_complete'] or r['product_annotation_complete']):continue
  checks.append(dict(subject=r['subject'],source=r['source'],source_sha256=r['source_sha256'],frame=r['frame'],image_sha256=r['image_sha256'],image_path=str((ROOT/'outputs/merl_contact_pilot_v1'/r['image']).relative_to(ROOT)),hands=[h['box'] for h in r['hands']],products=[p['box'] for p in r['products']],hand_complete=r['hand_annotation_complete'],product_complete=r['product_annotation_complete'],ai_reviewed=True,human_verified=False))
 split=validate(train,checks);DATA.mkdir(parents=True);(REVIEW/'annotated').mkdir()
 for r in labels['rows']:
  im=cv2.imread(str(REVIEW/r['image']));im=im.copy()
  for cls,color in [('hands',(255,180,30)),('products',(40,240,80))]:
   for box in r[cls]:a,b,c,d=map(round,box);cv2.rectangle(im,(a,b),(c,d),color,2)
  cv2.rectangle(im,(0,0),(919,53),(20,20,20),-1)
  for y,text in [(22,f'AI LABELS S{r["subject"]} f{r["frame"]} | joint training: {r["joint_complete"]}'),(45,'Visible hands blue / handled products green | contact/release UNKNOWN')]:cv2.putText(im,text,(10,y),0,.5,(0,220,255),1)
  cv2.imwrite(str(REVIEW/'annotated'/Path(r['image']).name),im)
 for r in train:
  for sub in ('images','labels'):(DATA/sub/'train').mkdir(parents=True,exist_ok=True)
  name=Path(r['image_path']).name;shutil.copy2(ROOT/r['image_path'],DATA/'images/train'/name);lines=[]
  for cls,kind in enumerate(('hands','products')):
   for a,b,c,d in r[kind]:lines.append(f'{cls} {(a+c)/1840:.10f} {(b+d)/1360:.10f} {(c-a)/920:.10f} {(d-b)/680:.10f}\n')
  (DATA/'labels/train'/Path(name).with_suffix('.txt')).write_text(''.join(lines))
 # Trainer validation aliases training; check frames are kept completely outside trainer.
 (DATA/'fit_only.yaml').write_text('# Fit-only alias. Check frames must never enter training/checkpoint selection.\n'+yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/train',names={0:'visible_hand',1:'handled_product'})))
 manifest=dict(train=train,checks=checks,split=split,scope='Subject-separated same-camera AI development checks, not independent/human evaluation. Class-specific scoring excludes incomplete labels for that class.')
 (DATA/'frames.json').write_text(json.dumps(manifest,indent=2));(DATA/'review.json').write_text(json.dumps(labels,indent=2))
 # Verify raw provenance for every new sample, including exclusions.
 groups=defaultdict(dict)
 for r in labels['rows']:groups[r['source']][r['frame']]=r
 for source,wanted in groups.items():
  if sha(ROOT/source)!=next(iter(wanted.values()))['source_sha256']:raise ValueError('Changed video')
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early raw decode')
   if f in wanted:
    r=wanted[f];ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(REVIEW/r['image']).read_bytes():raise ValueError('Raw mismatch')
   f+=1
  cap.release()
 for r in train+checks:
  if sha(ROOT/r['image_path'])!=r['image_sha256']:raise ValueError('Changed input image')
 verification=dict(status='passed',raw_new_frames_verified=len(labels['rows']),training_images=len(train),training_hand_boxes=sum(len(r['hands']) for r in train),training_product_boxes=sum(len(r['products']) for r in train),training_negatives=sum(not r['hands'] and not r['products'] for r in train),excluded_joint_frames=len(labels['rows'])-len(train),hand_check_images=sum(r['hand_complete'] for r in checks),product_check_images=sum(r['product_complete'] for r in checks),split=split,subject_leakage=False)
 (REVIEW/'data_verification.json').write_text(json.dumps(verification,indent=2));print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
