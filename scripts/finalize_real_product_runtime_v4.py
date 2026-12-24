"""Record full-output verification without replacing the historical default."""
import json
from pathlib import Path
from report_real_store_video_run import total_scores,score
import csv
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/real_product_runtime_v4'

def main():
 first=(ROOT/'outputs/real_product_runtime_v4/full_video.log').read_text().splitlines()[0]
 run=Path(first.split('Run directory: ',1)[1]);summary=json.loads((run/'summary.json').read_text());report=json.loads((OUT/'report.json').read_text())
 if summary['status']!='complete' or summary['frames_processed']!=9034 or summary['verified_output_frames']!=9034:raise ValueError('Incomplete output verification')
 labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text());preds=defaultdict(list);results=[]
 for s in summary['summaries']:
  for r in csv.DictReader(open(run/Path(s['source']).stem/'detections.csv')):
   if r['class']=='held_product':preds[(s['source'],int(r['frame']))].append(([float(r[k]) for k in ['x1','y1','x2','y2']],float(r['confidence'])))
 for r in labels:
  a,b,c,d=r['crop_xyxy'];local=[]
  for (x,y,z,t),conf in preds[(r['source'],r['frame'])]:
   if a<=(x+z)/2<c and b<=(y+t)/2<d:local.append(([max(0,x-a),max(0,y-b),min(480,z-a),min(480,t-b)],conf))
  gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
  results.append(dict(index=r['index'],counts=score(gt,local)))
 totals=total_scores(results,'counts')
 expected=report['results']['candidate']['original50']['summary']
 for k in ['tp','fp','fn']:
  if totals[k]!=expected[k]:raise ValueError('Full run does not reproduce stored-window model check')
 decision=dict(status='complete',passes_fixed_development_criteria=report['passes_criteria'],candidate=report['candidate'],full_run=str(run.relative_to(ROOT)),verified_frames=9034,full_run_original50=totals,default_changed=False,baseline_reference='outputs/real_store_video_runs/run_f6dc8e98',independent_evaluation=False,human_verified=False,remaining_known_error='Stocked shelf packet falsely detected at IMG_1471 frame 1580; person-search misses and tracking accuracy remain unscored.')
 (OUT/'decision.json').write_text(json.dumps(decision,indent=2));(run/'role.json').write_text(json.dumps(dict(role='v4_development_candidate',default_changed=False,independent_evaluation=False),indent=2))
 pointer=ROOT/'outputs/real_store_latest_video_run.json';p=json.loads(pointer.read_text())
 if p['run']==str(run.relative_to(ROOT)):
  p.update(role='v4_development_candidate',default_changed=False,baseline_reference_run=decision['baseline_reference']);pointer.write_text(json.dumps(p,indent=2))
 html=(OUT/'index.html').read_text();html=html.replace('<h1>Runtime-context correction experiment</h1>','<h1>Runtime-context correction experiment</h1><p><a href="../../real_store_video_runs/'+run.name+'/index.html">All five annotated videos and verified screenshots</a> · <a href="decision.json">Full-run verification and decision</a></p>');(OUT/'index.html').write_text(html)
 lines=['# V4 runtime correction result','', 'Fixed development checks passed. The default remains the preserved baseline; V4 is a separate development candidate.','', '| Check | Baseline TP / FP / FN | V4 TP / FP / FN |','|---|---|---|']
 for key,desc in [('original50','Original 50 moments, runtime windows'),('runtime','Five runtime windows'),('regression','Previous ten regression crops')]:
  b=report['results']['baseline'][key]['summary'];c=report['results']['candidate'][key]['summary'];lines.append(f"| {desc} | {b['tp']} / {b['fp']} / {b['fn']} | {c['tp']} / {c['fp']} / {c['fn']} |")
 lines+=['',f"All 9,034 output frames were re-decoded and structurally verified. The actual full run reproduced **{totals['tp']} matches, {totals['fp']} false boxes and {totals['fn']} misses** at the original 50 labeled moments.",'','The runtime panel has overlapping views of two held packets. All labels are AI-reviewed, and all source sessions are related development footage. These figures are not independent accuracy. A shelf false box remains at IMG_1471 frame 1580.','',f'[Open all five videos](../../real_store_video_runs/{run.name}/index.html).']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
