"""Post-evaluation diagnostics; no tuning or changes to frozen results."""
import json
from collections import defaultdict,Counter
from pathlib import Path
from run_real_store_videos import ROOT
from associate_real_products import read_detections
from merl_event_proposals import SETTINGS
OUT=ROOT/'outputs/merl_events_v1'
def main():
 labels=json.loads((ROOT/'scripts/annotations/merl_events_v1.json').read_text());links=json.loads((ROOT/'outputs/merl_product_continuity_v1/dense_links.json').read_text())['candidate'];tracks=json.loads((ROOT/'outputs/merl_product_continuity_v1/continuity_rows.json').read_text())['candidate'];infos=json.loads((ROOT/'outputs/merl_person_association_v2/detections/summary.json').read_text())['summaries'];report=[]
 for s in infos:
  stem=Path(s['source']).stem;frames=read_detections(ROOT/'outputs/merl_person_association_v2/detections'/stem/'detections.csv',s['frames_processed'],920,680);ls=defaultdict(list);ts=defaultdict(list)
  for r in links[stem]:ls[r['frame']].append(r)
  for r in tracks[stem]:ts[r['frame']].append(r)
  for label in labels['events']:
   if label['subject']!=stem.split('_')[0]:continue
   counts=Counter();groups=defaultdict(list)
   for f in range(label['start_frame'],label['end_frame']+1):
    counts['frames']+=1
    if not frames[f]['held_product']:counts['frames_without_product_detection']+=1
    for p,l,t in zip(frames[f]['held_product'],ls[f],ts[f]):
     counts['product_observations']+=1;y=(p['box'][1]+p['box'][3])/2
     if y<=SETTINGS['near_y']:counts['near_shelf_observations']+=1
     if l['linked_person_id'] is None:continue
     counts['linked_observations']+=1
     if y<=SETTINGS['near_y']:counts['linked_near_shelf_observations']+=1
     if y>=SETTINGS['far_y']:counts['linked_far_observations']+=1
     groups[t['continuity_id'],l['linked_person_id']].append((f,y))
   records=[]
   for key,rows in groups.items():
    run=[];runs=[]
    for r in rows:
     if run and r[0]-run[-1][0]>SETTINGS['maximum_gap']:runs.append(run);run=[]
     run.append(r)
    if run:runs.append(run)
    records.extend(dict(continuity_id=key[0],person_id=key[1],start=r[0][0],end=r[-1][0],observations=len(r),near_observations=sum(y<=SETTINGS['near_y'] for _,y in r),far_observations=sum(y>=SETTINGS['far_y'] for _,y in r)) for r in runs)
   report.append(dict(annotation_id=label['id'],counts=dict(counts),linked_runs=records,scope='All detected products in interval; not target-specific attribution. Counts diagnose available geometric evidence only.'))
 (OUT/'diagnostics.json').write_text(json.dumps(report,indent=2))
 for r in report:print(r['annotation_id'],r['counts'])
if __name__=='__main__':main()
