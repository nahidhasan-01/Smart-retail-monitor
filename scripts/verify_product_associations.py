"""Structural association audit; does not measure ownership accuracy."""
import csv,json
from pathlib import Path
from associate_real_products import ROOT,read_detections
from run_real_store_videos import sha

def main():
 out=ROOT/'outputs/real_product_association_v1';plan=json.loads((out/'plan.json').read_text());run=ROOT/plan['source_run'];summary=json.loads((run/'summary.json').read_text());total=0;linked=0
 if sha(ROOT/'scripts/associate_real_products.py')!=plan['script_sha256']:raise ValueError('Association code changed during run')
 for s in summary['summaries']:
  stem=Path(s['source']).stem
  if sha(run/stem/'detections.csv')!=plan['source_detection_hashes'][stem]:raise ValueError('Source detections changed')
  frames=read_detections(run/stem/'detections.csv',s['frames_processed'],s['width'],s['height']);rows=list(csv.DictReader(open(out/stem/'associations.csv')));seen=set()
  for r in rows:
   f=int(r['frame']);idx=int(r['product_index']);key=(f,idx)
   if key in seen:raise ValueError('Duplicate product association row')
   seen.add(key);p=frames[f]['held_product'][idx]
   if str(p['track_id'] if p['track_id'] is not None else '')!=r['product_track_id'] or int(r['detection_row'])!=p['detection_row']:raise ValueError('Wrong source product row')
   if r['status']=='linked':
    linked+=1
    if not r['linked_person_id'] or int(r['linked_person_id']) not in {v['track_id'] for v in frames[f]['person']}:raise ValueError('Link to absent person')
    if int(r['confirmation_observations'])<plan['settings']['confirmation_observations']:raise ValueError('Premature link')
   elif r['linked_person_id']:raise ValueError('Uncertain detection exported as linked')
  if len(rows)!=s['detections_by_class'].get('held_product',0):raise ValueError('Missing product rows')
  total+=len(rows)
 result=dict(status='passed',product_detection_rows=total,linked_detection_rows=linked,checks=['Frozen code and detections unchanged','Exactly one association row per product detection','Every linked person detected in same frame','Every link meets temporal confirmation minimum','No tentative or uncertain rows exported as linked'],association_accuracy=None)
 (out/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
