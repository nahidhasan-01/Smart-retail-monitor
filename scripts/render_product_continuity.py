"""Show continuity IDs alongside untouched raw IDs on full videos and short comparisons."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from associate_real_products import read_detections
OUT=ROOT/'outputs/merl_product_continuity_v1'
SOURCE=ROOT/'outputs/merl_person_association_v2'

def draw(im,current,links,identities,candidate):
 im=im.copy();people={p['track_id']:p for p in current['person']}
 for person in current['person']:
  a,b,c,d=person['box'];cv2.rectangle(im,(round(a),round(b)),(round(c),round(d)),(255,170,40),2);cv2.putText(im,f'P{person["track_id"]}',(round(a),max(95,round(b)-4)),0,.5,(255,170,40),1)
 for p,link,identity in zip(current['held_product'],links,identities):
  a,b,c,d=p['box'];owner=link['linked_person_id'];raw='?' if p['track_id'] is None else str(p['track_id']);cid=identity['continuity_id'];text=(f'C{cid} / R{raw}' if cid is not None else f'continuity {identity["continuity_status"]} / R{raw}') if candidate else f'raw R{raw}';color=(40,255,70);cv2.rectangle(im,(round(a),round(b)),(round(c),round(d)),color,2);cv2.putText(im,text,(max(0,round(a)),max(95,round(b)-6)),0,.43,color,1)
  if owner is not None:
   if owner not in people or link['confirmation_observations']<3:raise ValueError('Link to absent person/premature link')
   if candidate and (cid is None or identity['continuity_observations']<3):raise ValueError('Unconfirmed continuity used for association')
   x,y,z,t=people[owner]['box'];cv2.line(im,(round((a+c)/2),round((b+d)/2)),(round((x+z)/2),round((y+t)/2)),(0,220,255),2);cv2.putText(im,f'P{owner} candidate link',(round(a),min(670,round(d)+15)),0,.42,(0,220,255),1)
 cv2.rectangle(im,(0,0),(920,81),(20,20,20),-1);title='CONTINUITY C IDs | original R IDs retained' if candidate else 'BASELINE | original raw product R IDs'
 for y,text in [(22,title),(46,'Experimental spatial/temporal support, not verified ownership or actions'),(70,'No boxes invented through detection gaps; ambiguity remains uncertain')]:cv2.putText(im,text,(12,y),0,.49,(0,220,255),1)
 return im

def main():
 if (OUT/'render_report.json').exists() or (OUT/'videos').exists():raise ValueError('Refusing overwrite renders')
 evaluation=json.loads((OUT/'evaluation.json').read_text())
 if not evaluation['passes_development_gate']:raise ValueError('Development criteria failed')
 (OUT/'videos').mkdir();(OUT/'clips').mkdir();infos=json.loads((SOURCE/'detections/summary.json').read_text())['summaries'];links=json.loads((OUT/'dense_links.json').read_text());tracks=json.loads((OUT/'continuity_rows.json').read_text());labels=json.loads((ROOT/'scripts/annotations/merl_product_continuity_v1.json').read_text())['rows'];plan=dict(dense_links_sha256=sha(OUT/'dense_links.json'),continuity_rows_sha256=sha(OUT/'continuity_rows.json'),source_hashes={s['source']:sha(ROOT/s['source']) for s in infos},input_detection_hashes={Path(s['source']).stem:sha(SOURCE/'detections'/Path(s['source']).stem/'detections.csv') for s in infos},code_sha256=sha(Path(__file__)),default_changed=False)
 (OUT/'render_plan.json').write_text(json.dumps(plan,indent=2));reports=[];clip_reports=[]
 for s in infos:
  stem=Path(s['source']).stem;folder=OUT/'videos'/stem;folder.mkdir();current_frames=read_detections(SOURCE/'detections'/stem/'detections.csv',s['frames_processed'],920,680);indexed_links={m:defaultdict(list) for m in ['baseline','candidate']};indexed_tracks={m:defaultdict(list) for m in ['baseline','candidate']}
  for m in indexed_links:
   for r in links[m][stem]:indexed_links[m][r['frame']].append(r)
   for r in tracks[m][stem]:indexed_tracks[m][r['frame']].append(r)
  window=sorted([r for r in labels if Path(r['source']).stem==stem],key=lambda x:x['frame']);start,end=window[0]['frame'],window[-1]['frame'];key=window[0]['sequence'];states={r['frame']:r['status'] for r in window};cap=cv2.VideoCapture(str(ROOT/s['source']));writer=cv2.VideoWriter(str(folder/'tracked.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(920,680));clip=cv2.VideoWriter(str(OUT/'clips'/f'{key}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),s['fps'],(1840,680));n=0;clipn=0;export=[];counts=Counter()
  if not cap.isOpened() or not writer.isOpened() or not clip.isOpened():raise ValueError('Cannot open video input/output')
  try:
   while True:
    ok,im=cap.read()
    if not ok:break
    current=current_frames[n];candidate=indexed_links['candidate'][n];identities=indexed_tracks['candidate'][n]
    if len(candidate)!=len(identities) or len(candidate)!=len(current['held_product']):raise ValueError('Detection row coverage differs')
    picture=draw(im,current,candidate,identities,True);writer.write(picture)
    for p,r,t in zip(current['held_product'],candidate,identities):
     counts[t['continuity_status']]+=1;row=dict(frame=n,detection_row=p['detection_row'],product_index=r['product_index'],raw_product_track_id=p['track_id'],continuity_id=t['continuity_id'],tentative_continuity_id=t['tentative_continuity_id'],continuity_status=t['continuity_status'],continuity_reason=t['continuity_reason'],continuity_observations=t['continuity_observations'],spatial_match_score=t['spatial_match_score'],association_track_id=r['product_track_id'],candidate_person_id=r['candidate_person_id'],linked_person_id=r['linked_person_id'],association_status=r['status'],association_reason=r['reason'],association_observations=r['confirmation_observations']);export.append(row)
    if start<=n<=end:
     old=draw(im,current,indexed_links['baseline'][n],indexed_tracks['baseline'][n],False);pair=cv2.hconcat([old,picture]);cv2.putText(pair,f'Dense target review: {states[n]} | frame {n}',(12,670),0,.5,(255,230,150),1);clip.write(pair);clipn+=1
    name=f'frame_{n:06}.jpg'
    if name in s['samples'] or n==int(key.split('_')[1]):cv2.imwrite(str(folder/name),picture)
    n+=1
  finally:cap.release();writer.release();clip.release()
  if n!=s['frames_processed'] or clipn!=41:raise ValueError('Incomplete raw decode')
  if export:
   with (folder/'tracking.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
  verified=[]
  for file,width,expected in [(folder/'tracked.mp4',920,n),(OUT/'clips'/f'{key}.mp4',1840,41)]:
   cap=cv2.VideoCapture(str(file));total=0
   while True:
    ok,im=cap.read()
    if not ok:break
    if im.shape[:2]!=(680,width):raise ValueError('Output dimensions changed')
    total+=1
   cap.release()
   if total!=expected:raise ValueError('Output re-decode incomplete')
   verified.append(total)
  if len(export)!=s['detections_by_class']['held_product']:raise ValueError('Product observations changed')
  report=dict(video=stem,verified_frames=verified[0],product_observations=len(export),continuity_status_counts=dict(counts),tracking_csv_sha256=sha(folder/'tracking.csv'));reports.append(report);clip_reports.append(dict(sequence=key,verified_frames=verified[1]));print(json.dumps(report),flush=True)
 result=dict(status='complete',videos=reports,clips=clip_reports,verified_full_frames=sum(r['verified_frames'] for r in reports),verified_clip_frames=sum(r['verified_frames'] for r in clip_reports),product_observations=sum(r['product_observations'] for r in reports),default_changed=False,human_verified=False,independent_evaluation=False)
 (OUT/'render_report.json').write_text(json.dumps(result,indent=2));print('Render complete',flush=True)
if __name__=='__main__':main()
