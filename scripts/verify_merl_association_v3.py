"""Validate relationship labels, dense-link exports and untouched detector inputs."""
import csv,json,math,re
from collections import defaultdict
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
REVIEW=ROOT/'outputs/merl_association_review_v3'
SOURCE=ROOT/'outputs/merl_person_association_v2'
OUT=ROOT/'outputs/merl_association_v3_candidate'

def main():
 labels=json.loads((ROOT/'scripts/annotations/merl_association_v3.json').read_text());initial=json.loads((REVIEW/'plan.json').read_text());follow=json.loads((REVIEW/'followup/plan.json').read_text());render=json.loads((OUT/'plan.json').read_text());report=json.loads((OUT/'report.json').read_text());infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries'];by_source=defaultdict(list)
 if sha(ROOT/'scripts/annotations/merl_association_v3.json')!=initial['annotation_sha256'] or initial['annotation_sha256']!=follow['annotation_sha256']:raise ValueError('Labels changed after inference')
 for filename,key in [('scripts/associate_real_products.py','baseline_code_sha256'),('scripts/merl_overhead_association.py','candidate_code_sha256')]:
  if sha(ROOT/filename)!=initial[key]:raise ValueError('Frozen first candidate/baseline code changed')
 if sha(ROOT/'scripts/merl_association_hybrid.py')!=follow['candidate_sha256']:raise ValueError('Follow-up code changed')
 if sha(REVIEW/'evaluation.json')!=follow['parent_strict_evaluation_sha256'] or sha(REVIEW/'followup/dense_links.json')!=render['link_sha256']:raise ValueError('Frozen evaluation/links changed')
 for r in labels['rows']:
  if sha(REVIEW/r['image'])!=r['image_sha256'] or not r['ai_reviewed'] or r['human_verified']:raise ValueError('Image/review status changed')
  by_source[r['source']].append(r)
  if r['status']=='uncertain':
   if r['products'] or r['people']:raise ValueError('Uncertain frame silently labeled as reviewed')
   continue
  actor_ids={p['actor_id'] for p in r['people']}
  for p in r['products']:
   if p['held_by'] not in actor_ids or p['relationship']!='visibly_held':raise ValueError('Invalid relationship')
  for p in r['people']+r['products']:
   a,b,c,d=p['box']
   if not all(math.isfinite(v) for v in (a,b,c,d)) or not 0<=a<c<=920 or not 0<=b<d<=680:raise ValueError('Invalid label box')
 for source,rows in by_source.items():
  if sha(ROOT/source)!=rows[0]['source_sha256']:raise ValueError('Source changed')
  frames={r['frame']:r for r in rows};cap=cv2.VideoCapture(str(ROOT/source));frame=0
  while frame<=max(frames):
   ok,im=cap.read()
   if not ok:raise ValueError('Source ended early')
   if frame in frames:
    r=frames[frame];ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(REVIEW/r['image']).read_bytes():raise ValueError('Saved image not exact sequential raw frame')
   frame+=1
  cap.release()
 total=linked=0
 for s in infos:
  stem=Path(s['source']).stem;path=SOURCE/'detections'/stem/'detections.csv'
  if sha(path)!=initial['input_detection_hashes'][stem] or sha(path)!=render['input_hashes'][stem]:raise ValueError('Detector inputs changed')
  detections=read_detections(path,s['frames_processed'],920,680);rows=list(csv.DictReader(open(OUT/stem/'associations.csv')));seen=set()
  for r in rows:
   frame=int(r['frame']);idx=int(r['product_index']);key=(frame,idx)
   if key in seen:raise ValueError('Duplicate exported product')
   seen.add(key);p=detections[frame]['held_product'][idx]
   if p['detection_row']!=int(r['detection_row']) or (str(p['track_id']) if p['track_id'] is not None else '')!=r['product_track_id']:raise ValueError('Wrong source product')
   if r['status']=='linked':
    if not r['linked_person_id'] or int(r['linked_person_id']) not in {x['track_id'] for x in detections[frame]['person']} or int(r['confirmation_observations'])<3:raise ValueError('Unsupported link')
    linked+=1
   elif r['linked_person_id']:raise ValueError('Uncertain link exported as holding')
  if len(rows)!=s['detections_by_class']['held_product']:raise ValueError('Missing product rows')
  total+=len(rows)
 if report['verified_full_frames']!=12050 or total!=6738 or len(report['clips'])!=13:raise ValueError('Incomplete render')
 result=dict(status='passed',raw_frames_verified=len(labels['rows']),clear_frames=sum(r['status']=='reviewed' for r in labels['rows']),uncertain_frames=sum(r['status']=='uncertain' for r in labels['rows']),full_output_frames=12050,comparison_clips=13,clip_frames=sum(r['frames'] for r in report['clips']),unchanged_product_observations=total,linked_observation_rows=linked,independent_evaluation=False,human_verified=False,default_changed=False)
 (REVIEW/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
