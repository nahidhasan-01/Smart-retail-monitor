"""Versioned label audit/expansion and whole-subject check separation."""
import json,shutil,cv2,yaml
from pathlib import Path
from collections import defaultdict
from run_real_store_videos import ROOT,sha
from merl_fullframe_data import validate
REVIEW=ROOT/'outputs/merl_fullframe_review_v2';DATA=ROOT/'data/retail/merl_fullframe_v2'

def main():
 if DATA.exists():raise ValueError('Refusing overwrite')
 labels=json.loads((ROOT/'scripts/annotations/merl_fullframe_v2.json').read_text());audit=json.loads((ROOT/'scripts/annotations/merl_fullframe_v2_audit.json').read_text());prior=json.loads((ROOT/'data/retail/merl_fullframe_v1/frames.json').read_text());excluded={(r['subject'],r['frame']) for r in audit['excluded_prior_training']};old=[dict(r,origin='v1_audited_retained') for r in prior['train'] if (r['subject'],r['frame']) not in excluded];new=[dict(r,image_path=str((REVIEW/r['image']).relative_to(ROOT)),origin='new_v2_review') for r in labels['rows']]
 train=old+[r for r in new if r['split']=='train' and r['joint_complete']];checks=[r for r in new if r['split']=='check'];split=validate(train,checks);DATA.mkdir(parents=True);(REVIEW/'annotated').mkdir()
 for r in new:
  im=cv2.imread(str(ROOT/r['image_path']))
  for kind,color in [('hands',(255,180,30)),('products',(40,240,80))]:
   for box in r[kind]:a,b,c,d=map(round,box);cv2.rectangle(im,(a,b),(c,d),color,2)
  cv2.rectangle(im,(0,0),(919,70),(20,20,20),-1)
  for y,text in [(22,f'AI LABELS S{r["subject"]} f{r["frame"]} {r["split"]} | not predictions'),(44,f'Complete hand labels: {r["hand_complete"]}; complete product labels: {r["product_complete"]}'),(65,'Uncertain classes excluded from training/scoring; contact/release UNKNOWN')]:cv2.putText(im,text,(10,y),0,.47,(0,220,255),1)
  cv2.imwrite(str(REVIEW/'annotated'/Path(r['image_path']).name),im)
 for sub in ['images/train','labels/train']:(DATA/sub).mkdir(parents=True)
 for r in train:
  name=Path(r['image_path']).name;shutil.copy2(ROOT/r['image_path'],DATA/'images/train'/name);lines=[]
  for cls,kind in enumerate(('hands','products')):
   for a,b,c,d in r[kind]:lines.append(f'{cls} {(a+c)/1840:.10f} {(b+d)/1360:.10f} {(c-a)/920:.10f} {(d-b)/680:.10f}\n')
  (DATA/'labels/train'/Path(name).with_suffix('.txt')).write_text(''.join(lines))
 (DATA/'fit_only.yaml').write_text('# Validation aliases training only. New check subjects never passed to trainer.\n'+yaml.safe_dump(dict(path=str(DATA),train='images/train',val='images/train',names={0:'visible_hand',1:'handled_product'})))
 manifest=dict(train=train,checks=checks,split=split,old_training_exclusions=audit['excluded_prior_training'],scope='New joint-detector development check subjects27/28/29; same camera and AI labels, no final independent or human-accuracy claim.')
 (DATA/'frames.json').write_text(json.dumps(manifest,indent=2));(DATA/'new_review.json').write_text(json.dumps(labels,indent=2));(DATA/'audit.json').write_text(json.dumps(audit,indent=2))
 # Exact sequential decode verification for all new samples, including exclusions.
 groups=defaultdict(dict)
 for r in new:groups[r['source']][r['frame']]=r
 for source,wanted in groups.items():
  if sha(ROOT/source)!=next(iter(wanted.values()))['source_sha256']:raise ValueError('Video changed')
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f in wanted:
    r=wanted[f];ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(ROOT/r['image_path']).read_bytes():raise ValueError('Raw sample differs')
   f+=1
  cap.release()
 for r in train+checks:
  if sha(ROOT/r['image_path'])!=r['image_sha256']:raise ValueError('Raw image changed')
 result=dict(status='passed',new_raw_frames_verified=len(new),training_images=len(train),training_hand_boxes=sum(len(r['hands']) for r in train),training_product_boxes=sum(len(r['products']) for r in train),training_negatives=sum(not r['hands'] and not r['products'] for r in train),new_training_images=sum(r['origin']=='new_v2_review' for r in train),excluded_new_training_images=sum(r['split']=='train' and not r['joint_complete'] for r in new),old_training_frames_excluded=len(excluded),check_images=len(checks),hand_check_images=sum(r['hand_complete'] for r in checks),product_check_images=sum(r['product_complete'] for r in checks),hand_check_targets=sum(len(r['hands']) for r in checks if r['hand_complete']),product_check_targets=sum(len(r['products']) for r in checks if r['product_complete']),split=split,subject_leakage=False)
 (REVIEW/'data_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
