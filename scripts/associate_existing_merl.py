"""Adapt preserved MERL-specific V5 detections for the association prototype."""
import csv,json,os
from pathlib import Path
from collections import Counter
from run_real_store_videos import ROOT,sha
from associate_real_products import run_video,CONFIG
OUT=ROOT/'outputs/merl_association_v1'

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite MERL association')
 OUT.mkdir();normalized=OUT/'normalized_input';normalized.mkdir();associations=OUT/'associations';associations.mkdir();summaries=[];results=[];inputs=[]
 for group in [32,33,34]:
  matches=list((ROOT/f'outputs/aisle_multisession_review/video/group{group}').glob('*/summary.json'))
  if len(matches)!=1:raise ValueError('Expected one preserved full MERL run')
  parent=matches[0].parent;old=json.loads(matches[0].read_text());stem=Path(old['source']).stem;folder=normalized/stem;folder.mkdir();count=old['frames_processed'];frames=set();counts=Counter()
  with (folder/'detections.csv').open('w',newline='') as target:
   w=csv.DictWriter(target,fieldnames=['frame','time_seconds_approx','class','track_id','confidence','x1','y1','x2','y2']);w.writeheader()
   for r in csv.DictReader(open(parent/'detections.csv')):
    kind='held_product' if r['class']=='product' else r['class'];w.writerow(dict(frame=r['frame'],time_seconds_approx=r['time_seconds'],**{'class':kind},track_id=r['track_id'],confidence=r['confidence'],**{k:r[k] for k in ['x1','y1','x2','y2']}));counts[kind]+=1
  os.symlink(str((parent/'annotated.mp4').resolve()),folder/'annotated.mp4')
  sampleframes=sorted({round((count-1)*f) for f in [0,.15,.3,.45,.6,.75,.9,.99]})
  s=dict(source=str(Path(old['source']).relative_to(ROOT)),frames_processed=count,width=920,height=680,fps=old['fps'],detections_by_class=dict(counts),samples=[f'frame_{f:06}.jpg' for f in sampleframes]);summaries.append(s)
  inputs.append(dict(summary=str(matches[0].relative_to(ROOT)),summary_sha256=sha(matches[0]),detections_sha256=sha(parent/'detections.csv'),model=old['product_model']))
  r=run_video(normalized,associations,s,True);results.append(r);print(json.dumps(r),flush=True)
 (normalized/'summary.json').write_text(json.dumps(dict(status='complete',summaries=summaries),indent=2));(OUT/'report.json').write_text(json.dumps(dict(status='complete',source_model='Preserved MERL-specific selected V5',input_runs=inputs,settings=CONFIG,frames=sum(r['frames'] for r in results),verified_output_frames=sum(r['verified_output_frames'] for r in results),videos=results,normalization='New derivative CSV aliases MERL product to held_product for association schema only. Original model class name, source CSVs, model and videos unchanged. Existing target was carried visible products in lower aisle ROI.',independent_evaluation=False,association_accuracy=None),indent=2))
 cards=[]
 for s,r in zip(summaries,results):
  stem=r['video'];cards.append(f'<section><h2>{stem}</h2><p>{r["status_counts"]}</p><p><a href="associations/{stem}/associated.mp4">Full association video</a> · <a href="associations/{stem}/associations.csv">All association rows</a></p>'+''.join(f'<img src="associations/{stem}/{name}" width="460">' for name in s['samples'])+'</section>')
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL-specific model association</title><style>body{font:16px system-ui;background:#18212b;color:white;margin:24px}a{color:#9ce}img{max-width:48%;margin:4px}</style><h1>MERL-specific V5 model + experimental association</h1><p>Three previously reviewed subjects, using preserved full-video detections. Yellow links suggest proximity after temporal confirmation; they do not prove ownership or actions. No new training or model selection. Counts are detection-frame rows, not accuracy.</p><p><a href="../merl_transfer_review_v1/index.html">Real-video V4 transfer check and action-label timelines</a></p>'+''.join(cards));print('Complete',OUT,flush=True)
if __name__=='__main__':main()
