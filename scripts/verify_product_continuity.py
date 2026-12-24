"""Verify raw-label provenance, identity namespaces and no invented detections."""
import csv,json,math
from pathlib import Path
from collections import defaultdict
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
REVIEW=ROOT/'outputs/merl_product_continuity_review_v1'
OUT=ROOT/'outputs/merl_product_continuity_v1'
SOURCE=ROOT/'outputs/merl_person_association_v2'

def main():
 plan=json.loads((OUT/'plan.json').read_text());render=json.loads((OUT/'render_plan.json').read_text());report=json.loads((OUT/'render_report.json').read_text());labels=json.loads((ROOT/'scripts/annotations/merl_product_continuity_v1.json').read_text());infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries']
 for filename,key in [('scripts/product_continuity.py','continuity_code_sha256'),('scripts/merl_association_hybrid.py','association_code_sha256'),('scripts/review_merl_association_followup.py','matching_code_sha256'),('scripts/annotations/merl_product_continuity_v1.json','dense_annotation_sha256'),('scripts/annotations/merl_continuity_keyframes_v1.json','keyframe_sha256'),('scripts/annotations/merl_association_v3.json','prior_annotation_sha256')]:
  if sha(ROOT/filename)!=plan[key]:raise ValueError('Frozen code/labels changed: '+filename)
 if sha(OUT/'dense_links.json')!=render['dense_links_sha256'] or sha(OUT/'continuity_rows.json')!=render['continuity_rows_sha256']:raise ValueError('Dense output changed')
 bysource=defaultdict(dict)
 for r in labels['rows']:
  if not r['ai_reviewed'] or r['human_verified'] or r['status'] not in ('reviewed','uncertain') or sha(REVIEW/r['image'])!=r['image_sha256']:raise ValueError('Invalid review/hash')
  bysource[r['source']][r['frame']]=r
  for item in r['products']+r['people']:
   a,b,c,d=item['box']
   if not all(math.isfinite(x) for x in [a,b,c,d]) or not 0<=a<c<=920 or not 0<=b<d<=680:raise ValueError('Invalid proposed box')
 for source,wanted in bysource.items():
  if sha(ROOT/source)!=next(iter(wanted.values()))['source_sha256'] or sha(ROOT/source)!=render['source_hashes'][source]:raise ValueError('Source video changed')
  cap=cv2.VideoCapture(str(ROOT/source));i=0
  while i<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early raw decode end')
   if i in wanted:
    ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(REVIEW/wanted[i]['image']).read_bytes():raise ValueError('Raw sample not exact sequential frame')
   i+=1
  cap.release()
 totals=0
 for s in infos:
  stem=Path(s['source']).stem;path=SOURCE/'detections'/stem/'detections.csv'
  if sha(path)!=plan['input_hashes'][stem] or sha(path)!=render['input_detection_hashes'][stem]:raise ValueError('Detector inputs changed')
  original=read_detections(path,s['frames_processed'],920,680);rows=list(csv.DictReader(open(OUT/'videos'/stem/'tracking.csv')));seen=set();confirmed_by_frame=defaultdict(set)
  for r in rows:
   f=int(r['frame']);idx=int(r['product_index']);key=(f,idx)
   if key in seen:raise ValueError('Duplicate export')
   seen.add(key);p=original[f]['held_product'][idx]
   if int(r['detection_row'])!=p['detection_row'] or r['raw_product_track_id']!=(str(p['track_id']) if p['track_id'] is not None else ''):raise ValueError('Raw ID/row changed')
   cid=r['continuity_id']
   if cid:
    if cid in confirmed_by_frame[f] or r['continuity_status']!='confirmed' or int(r['continuity_observations'])<3:raise ValueError('Duplicate/premature continuity ID')
    confirmed_by_frame[f].add(cid)
   if r['linked_person_id']:
    if not cid or r['association_track_id']!=cid or int(r['association_observations'])<3 or int(r['linked_person_id']) not in {p['track_id'] for p in original[f]['person']}:raise ValueError('Unsupported association')
   elif r['association_status']=='linked':raise ValueError('Linked row missing person')
  if len(rows)!=s['detections_by_class']['held_product']:raise ValueError('Missing/invented product detections')
  totals+=len(rows)
 if totals!=6738 or report['verified_full_frames']!=12050 or report['verified_clip_frames']!=123:raise ValueError('Incomplete renders')
 result=dict(status='passed',dense_raw_frames_verified=123,dense_reviewed_frames=115,dense_uncertain_frames=8,verified_full_video_frames=12050,verified_comparison_clip_frames=123,raw_product_observations_preserved=totals,checks=['Frozen code/labels and detector input hashes unchanged','All raw samples reproduced by sequential decoding','Exactly one derived row per original product detection','Raw IDs kept in separate namespace','At most one current detection per confirmed continuity ID','Continuity and association confirmation minimums enforced','No links to absent people; no synthesized gap detections'],independent_evaluation=False,human_verified=False,default_changed=False)
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
