"""Freeze, replay, render, and verify exploratory shelf-motion proposals."""
import csv,html,json
from collections import defaultdict,Counter
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
from merl_action_labels import read_intervals,active_slots
from merl_event_proposals import ShelfMotionProposer,SETTINGS
OUT=ROOT/'outputs/merl_events_v1'
INPUT=ROOT/'outputs/merl_person_association_v2/detections'
CONT=ROOT/'outputs/merl_product_continuity_v1'
LABEL=ROOT/'scripts/annotations/merl_events_v1.json'
OFFICIAL='https://www.merl.com/research/downloads/MERL_Shopping_Dataset'

def dump(path,data):path.write_text(json.dumps(data,indent=2))

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite event experiment')
 annotations=json.loads(LABEL.read_text());infos=json.loads((INPUT/'summary.json').read_text())['summaries']
 links=json.loads((CONT/'dense_links.json').read_text())['candidate'];tracks=json.loads((CONT/'continuity_rows.json').read_text())['candidate']
 OUT.mkdir();(OUT/'clips').mkdir()
 plan=dict(settings=SETTINGS,algorithm_sha256=sha(ROOT/'scripts/merl_event_proposals.py'),runner_sha256=sha(Path(__file__)),annotation_sha256=sha(LABEL),input_hashes={str(p.relative_to(ROOT)):sha(p) for p in [CONT/'dense_links.json',CONT/'continuity_rows.json']+[INPUT/Path(s['source']).stem/'detections.csv' for s in infos]},source_hashes={w['source']:w['source_sha256'] for w in annotations['windows']},scope='Experimental geometry-only proposals, not recognized or verified outcomes. Existing seen subjects32-34; no independent test. No tuning after this freeze.',scoring='One-to-one temporal support coverage: same kind, proposal endpoint within coarse annotated interval. No actor/item identity accuracy claim; unmatched reviewed-window proposals require visual review, not certified false positives. Uncertain endpoints excluded. All other full-video proposals unassessed.',default_changed=False)
 dump(OUT/'plan.json',plan)
 convention=dict(official_source=OFFICIAL,official_action_names=['Reach To Shelf','Retract From Shelf','Hand In Shelf','Inspect Product','Inspect Shelf'],cell_to_name_mapping_verified=False,index_base_verified=False,mat_projection='ASSUMED one-based inclusive for display only; preserve numbered slots and raw endpoints. Not an inference input or event ground truth.',new_annotations='Zero-based decoded raw frame indices, inclusive. Proposal engine never reads MAT labels.')
 dump(OUT/'label_conventions.json',convention)
 all_events={};rendered=[];csvrows=[]
 for s in infos:
  stem=Path(s['source']).stem;subject=stem.split('_')[0];n=s['frames_processed'];window=next(w for w in annotations['windows'] if w['subject']==subject)
  frames=read_detections(INPUT/stem/'detections.csv',n,920,680);bylink=defaultdict(list);bytrack=defaultdict(list)
  for r in links[stem]:bylink[r['frame']].append(r)
  for r in tracks[stem]:bytrack[r['frame']].append(r)
  engine=ShelfMotionProposer();events=[]
  for f in range(n):
   products=frames[f]['held_product'];ls=bylink[f];ts=bytrack[f]
   if not len(products)==len(ls)==len(ts):raise ValueError('Coverage mismatch')
   people={p['track_id'] for p in frames[f]['person']};observations=[]
   for index,(p,l,t) in enumerate(zip(products,ls,ts)):
    if l['product_index']!=index or t['product_index']!=index or t['detection_row']!=p['detection_row']:raise ValueError('Row alignment mismatch')
    cid=t['continuity_id'];owner=l['linked_person_id']
    if owner is not None:
     if owner not in people or cid is None or t['continuity_observations']<3 or l['confirmation_observations']<3:raise ValueError('Invalid confirmed observation')
     observations.append(dict(continuity_id=cid,linked_person_id=owner,box=p['box']))
   events.extend(engine.step(f,observations))
  for i,event in enumerate(events):event.update(id=f'{stem}_E{i+1}',source=s['source'],subject=subject)
  all_events[stem]=events;csvrows.extend(events)
  # MAT slots are context overlays only; not mapped to action names.
  intervals=read_intervals(ROOT/f'data/MERL_Shopping_Dataset/labels/{subject}_1_label.mat',n,index_base=1)
  dump(OUT/f'{stem}_raw_action_intervals.json',intervals)
  cap=cv2.VideoCapture(str(ROOT/s['source']));file=OUT/'clips'/f'{stem}.mp4';writer=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),30,(920,680));count=0;f=0
  if not cap.isOpened() or not writer.isOpened():raise ValueError('Cannot open video')
  while f<=window['end_frame']:
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f>=window['start_frame']:
    for y,color in [(SETTINGS['shelf_edge_y'],(255,200,0)),(SETTINGS['near_y'],(0,220,255)),(SETTINGS['far_y'],(0,220,255))]:cv2.line(im,(0,y),(919,y),color,1)
    for p,l,t in zip(frames[f]['held_product'],bylink[f],bytrack[f]):
     a,b,c,d=map(round,p['box']);cv2.rectangle(im,(a,b),(c,d),(50,240,70),2);cv2.putText(im,f'C{t["continuity_id"]} / P{l["linked_person_id"]}',(a,max(100,b-6)),0,.4,(50,240,70),1)
    # Future events are never displayed before their endpoint.
    recent=[e for e in events if e['end_frame']<=f<e['end_frame']+30]
    display=' | '.join(e['kind'] for e in recent) or 'No current motion proposal (does not mean no action)'
    cv2.rectangle(im,(0,0),(919,90),(20,20,20),-1)
    for y,text in [(20,f'EXPERIMENTAL | {stem} | raw frame {f}'),(42,display),(63,'Needs visual confirmation; no ownership or item-transfer proof'),(84,f'MAT numbered slots {active_slots(intervals,f)} | ASSUMED 1-based inclusive')]:cv2.putText(im,text,(10,y),0,.46,(0,220,255),1)
    writer.write(im);count+=1
   f+=1
  cap.release();writer.release();check=cv2.VideoCapture(str(file));decoded=0
  while True:
   ok,im=check.read()
   if not ok:break
   if im.shape!=(680,920,3):raise ValueError('Wrong output dimensions')
   decoded+=1
  check.release()
  if decoded!=count or count!=window['end_frame']-window['start_frame']+1:raise ValueError('Incomplete clip')
  rendered.append(dict(source=s['source'],file=str(file.relative_to(OUT)),start_frame=window['start_frame'],end_frame=window['end_frame'],verified_frames=decoded,full_source_frames_processed=n,proposals=len(events)))
 dump(OUT/'events.json',all_events)
 if csvrows:
  with (OUT/'events.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
 matches=[];used=set();assessed=[];excluded=[];outside=[]
 for stem,events in all_events.items():
  window=next(w for w in annotations['windows'] if Path(w['source']).stem==stem)
  for e in events:
   if not window['start_frame']<=e['end_frame']<=window['end_frame']:outside.append(e['id']);continue
   if any(u['subject']==e['subject'] and u['start_frame']<=e['end_frame']<=u['end_frame'] for u in annotations['uncertain_intervals']):excluded.append(e['id']);continue
   assessed.append(e)
 for gt in annotations['events']:
  candidates=[e for e in assessed if e['id'] not in used and e['subject']==gt['subject'] and e['kind']==gt['kind']+'_candidate' and gt['start_frame']<=e['end_frame']<=gt['end_frame']]
  best=min(candidates,key=lambda e:abs(e['end_frame']-(gt['start_frame']+gt['end_frame'])/2)) if candidates else None
  if best:used.add(best['id'])
  matches.append(dict(annotation_id=gt['id'],kind=gt['kind'],subject=gt['subject'],temporal_support_proposal=best['id'] if best else None,status='temporal_support_only' if best else 'not_proposed'))
 report=dict(status='complete_exploratory_prototype',total_full_video_proposals=sum(map(len,all_events.values())),full_source_frames_processed=sum(r['full_source_frames_processed'] for r in rendered),verified_clip_frames=sum(r['verified_frames'] for r in rendered),coarse_reviewed_events=len(matches),events_with_temporal_support=sum(r['temporal_support_proposal'] is not None for r in matches),matches=matches,unmatched_window_proposals_need_review=[e['id'] for e in assessed if e['id'] not in used],uncertain_window_proposals=excluded,unassessed_outside_windows=outside,per_video=rendered,independent_evaluation=False,human_verified=False,outcome_accuracy=None,default_changed=False,limitations=['Sampled AI outcome annotations, not dense or independent ground truth.','Temporal match does not verify same product or actor.','Shelf contact is above product-detector ROI; missing approaches cause missed proposals.','Occlusion, raw-track fragmentation and link gaps suppress proposals.','Moving an already-held item near a shelf can generate a proposal without a transfer.','No bag, basket, pocket or theft conclusions.'])
 dump(OUT/'evaluation.json',report)
 # Verify frozen inputs and output provenance after all processing.
 for path,digest in plan['input_hashes'].items():
  if sha(ROOT/path)!=digest:raise ValueError('Input changed')
 for path,digest in plan['source_hashes'].items():
  if sha(ROOT/path)!=digest:raise ValueError('Source changed')
 if sha(LABEL)!=plan['annotation_sha256']:raise ValueError('Labels changed')
 for name,digest in annotations['review_image_hashes'].items():
  if sha(ROOT/'outputs/merl_event_review_v1'/name)!=digest:raise ValueError('Review image changed')
 dump(OUT/'verification.json',dict(status='passed',frozen_inputs_unchanged=True,verified_clip_frames=report['verified_clip_frames'],source_frames_replayed=report['full_source_frames_processed'],default_changed=False))
 cards=''.join(f'<h2>{html.escape(Path(r["source"]).stem)}</h2><p>Raw frames {r["start_frame"]}–{r["end_frame"]}; {r["proposals"]} proposals across full source.</p><video controls preload="metadata" width="920" src="{r["file"]}"></video>' for r in rendered)
 rows=''.join(f'<tr><td>{m["annotation_id"]}</td><td>{m["temporal_support_proposal"] or "not proposed"}</td></tr>' for m in matches)
 (OUT/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>MERL shelf-event prototype</title><style>body{{font:17px system-ui;max-width:1000px;margin:30px auto;background:#151921;color:#eee}}video{{max-width:100%}}a{{color:#80caff}}td{{padding:8px;border:1px solid #777}}</style><h1>MERL shelf-event prototype</h1><p>Experimental motion proposals needing visual confirmation. {report["events_with_temporal_support"]}/{len(matches)} coarse AI-reviewed events have temporal support. This is not outcome accuracy. Default pipeline unchanged.</p><p>Near-shelf product motion alone cannot prove pickup or return. Missing proposal does not mean no interaction. Raw action slots use unverified one-based indexing for context only.</p><p><a href="evaluation.json">Evaluation and limitations</a> · <a href="events.json">All proposals</a> · <a href="verification.json">Verification</a> · <a href="../../scripts/annotations/merl_events_v1.json">Provisional visual annotations</a></p><table><tr><th>Reviewed outcome</th><th>Temporal proposal support only</th></tr>{rows}</table>{cards}')
 print(json.dumps({k:v for k,v in report.items() if k not in ['matches','unassessed_outside_windows']},indent=2))
if __name__=='__main__':main()
