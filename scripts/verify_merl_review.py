"""Audit derivative MERL association exports against preserved input detections."""
import csv,json
from pathlib import Path
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections

def audit(input_run,output,summaries):
 total=linked=0
 for s in summaries:
  stem=Path(s['source']).stem;frames=read_detections(input_run/stem/'detections.csv',s['frames_processed'],s['width'],s['height']);rows=list(csv.DictReader(open(output/stem/'associations.csv')));seen=set()
  for r in rows:
   f=int(r['frame']);i=int(r['product_index']);key=(f,i)
   if key in seen:raise ValueError('Duplicate association row')
   seen.add(key);p=frames[f]['held_product'][i]
   if p['detection_row']!=int(r['detection_row']):raise ValueError('Wrong source row')
   if r['status']=='linked':
    if not r['linked_person_id'] or int(r['linked_person_id']) not in {p['track_id'] for p in frames[f]['person']} or int(r['confirmation_observations'])<3:raise ValueError('Unsupported association')
    linked+=1
   elif r['linked_person_id']:raise ValueError('Uncertain result labeled linked')
  if len(rows)!=s['detections_by_class'].get('held_product',0):raise ValueError('Missing product rows')
  total+=len(rows)
 return dict(status='passed',product_observation_rows=total,linked_observation_rows=linked,association_accuracy=None)

def main():
 root=ROOT/'outputs/merl_transfer_review_v1';inventory=json.loads((root/'inventory.json').read_text());sources=inventory['sources']
 for s in sources:
  if sha(ROOT/s['source'])!=s['sha256'] or sha(ROOT/s['label'])!=s['label_sha256']:raise ValueError('Original source/labels changed')
 transfer=json.loads((root/'detections/summary.json').read_text());specific=ROOT/'outputs/merl_association_v1';original=json.loads((specific/'normalized_input/summary.json').read_text())
 results=dict(inventory_sources_unchanged=len(sources),v4=audit(root/'detections',root/'associations',transfer['summaries']),merl_v5=audit(specific/'normalized_input',specific/'associations',original['summaries']))
 for r in json.loads((specific/'report.json').read_text())['input_runs']:
  if sha(ROOT/r['summary'])!=r['summary_sha256'] or sha((ROOT/r['summary']).parent/'detections.csv')!=r['detections_sha256']:raise ValueError('Historical MERL output changed')
 for folder in [root/'associations'/Path(s['source']).stem for s in transfer['summaries']]:
  timeline=list(csv.DictReader(open(folder/'ground_truth_label_slots.csv')));expected=next(s['frames_processed'] for s in transfer['summaries'] if Path(s['source']).stem==folder.name)
  if len(timeline)!=expected or any(int(r['frame'])!=i for i,r in enumerate(timeline)):raise ValueError('Incomplete GT timeline')
 (root/'verification.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
