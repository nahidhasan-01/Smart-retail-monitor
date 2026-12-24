"""Compare fixed-model/crop diagnostics and full-video coverage without test claims."""
import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
from report_real_store_video_run import score,total_scores
from finalize_real_product_ai_review import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/real_product_corrections_result'


def load_run(run,labels):
    summary=json.loads((run/'summary.json').read_text());by_source=defaultdict(set)
    for r in labels:by_source[r['source']].add(r['frame'])
    detections=defaultdict(list);clips=[];all_windows={}
    for s in summary['summaries']:
        folder=run/Path(s['source']).stem;verification=json.loads((folder/'verification.json').read_text())
        if verification['output_decoded_frames']!=s['frames_processed']:raise ValueError('Output verification incomplete')
        with (folder/'detections.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['class']=='held_product' and int(r['frame']) in by_source[s['source']]:
                    detections[(s['source'],int(r['frame']))].append(([float(r[k]) for k in ('x1','y1','x2','y2')],float(r['confidence'])))
        tracks=[t['detection_frames'] for t in verification['track_spans'] if t['class_name']=='person']
        clips.append(dict(source=s['source'],frames=s['frames_processed'],person_frames=s['frames_with_detections'].get('person',0),
            product_candidate_frames=s['frames_with_detections'].get('held_product',0),longest_person_track_frames=max(tracks,default=0),
            person_ids=verification['unique_ids_by_class']['person'],product_ids=verification['unique_ids_by_class']['held_product'],
            fallback_frames=s.get('frames_with_fallback_context',0)))
        if Path(s['source']).stem=='IMG_1469':
            wanted={250,267,280,534,804,1336}
            with (folder/'crop_proposals.csv').open(newline='') as f:
                for r in csv.DictReader(f):
                    if int(r['frame']) in wanted:all_windows.setdefault(int(r['frame']),[]).append([int(r[k]) for k in ('x1','y1','x2','y2')])
    scores=[]
    for r in labels:
        a,b,c,d=r['crop_xyxy'];gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
        local=[]
        for box,conf in detections[(r['source'],r['frame'])]:
            x1,y1,x2,y2=box
            if a<=(x1+x2)/2<c and b<=(y1+y2)/2<d:
                clipped=[max(0,x1-a),max(0,y1-b),min(480,x2-a),min(480,y2-b)]
                if clipped[2]>clipped[0] and clipped[3]>clipped[1]:local.append((clipped,conf))
        scores.append(dict(index=r['index'],counts=score(gt,local)))
    coverage=json.loads((ROOT/'outputs/real_product_corrections/person_coverage_checks.json').read_text())
    proxy=[]
    for r in coverage['rows']:
        a,b,c,d=r['ai_main_shopper_box'];point=[(a+c)/2,b+.65*(d-b)]
        proxy.append(dict(frame=r['frame'],lower_body_proxy=point,search_window_contains_proxy=any(x1<=point[0]<x2 and y1<=point[1]<y2 for x1,y1,x2,y2 in all_windows.get(r['frame'],[]))))
    return dict(run=str(run.relative_to(ROOT)),frames=summary['frames_processed'],verified_frames=summary['verified_output_frames'],
        training_moment_fit=total_scores(scores,'counts'),training_moment_rows=scores,clips=clips,
        lower_body_search_coverage=dict(matched=sum(p['search_window_contains_proxy'] for p in proxy),total=len(proxy),rows=proxy))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline-run',type=Path,required=True);p.add_argument('--candidate-run',type=Path,required=True);args=p.parse_args()
    baseline_run=args.baseline_run.resolve();candidate_run=args.candidate_run.resolve()
    labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text())
    model_report=json.loads((ROOT/'outputs/experiments/real_held_products_corrections_v3/report.json').read_text())
    if sha(ROOT/model_report['candidate'])!=model_report['candidate_sha256']:raise ValueError('Candidate weights changed')
    a=load_run(baseline_run,labels);b=load_run(candidate_run,labels)
    if a['frames']!=9034 or a['frames']!=b['frames'] or a['verified_frames']!=b['verified_frames']:raise ValueError('Full-video runs are not comparable')
    coverage=json.loads((ROOT/'outputs/real_product_corrections/person_coverage_checks.json').read_text())
    result=dict(independent_evaluation=False,human_verified=False,model_comparison=model_report,
        baseline_pipeline=a,candidate_pipeline=b,person_detector_sentinels=coverage,
        match_policy='Same confidence 0.25, NMS IoU 0.5 and matching IoU 0.5. Full-video scores use only predictions centered in the 50 reviewed training crops, clipped to crop boundaries. Not full-frame ground-truth scoring.',
        limitation='All recordings are related development footage. The 50 original crops are training data for both models. Ten exact regression crops were excluded from correction training, but same recordings and nearby frames are present. AI annotations, no independent human verification. Full-video experiment changes both product model and person-search strategy; not an isolated ablation.')
    OUT.mkdir(exist_ok=True)
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    rows=['# Real-store correction experiment','',
        'Completed a separately versioned correction experiment and reprocessed all five videos. Both runs contain 9,034 annotated frames, all re-decoded and CSV-verified. Original videos, baseline model and baseline results remain preserved.','',
        '## Changes','',
        '- Reviewed 47 candidates; retained 26 correction crops and 10 regression crops, excluding 11 ambiguous views. A proposed negative containing an orange box was labeled positive; a cut-off blurred product was excluded.',
        '- Training dataset: 76 crops, 86 held-product boxes, 18 negatives. Related source footage remains one conservative development group.',
        '- Warm-started from the existing held-product model for 20 fixed epochs at learning rate 0.0005; used the final checkpoint, not regression-selected best.pt.',
        '- Person input increased from 640 to 960; search regions retain missing person context for at most 15 frames. Cached context is not drawn or exported as a person detection, and never establishes ownership.','',
        '## Fixed model checks','',
        '| Check | Baseline TP / FP / FN | Candidate TP / FP / FN |','|---|---:|---:|']
    for key,title in [('original50','Original 50 training crops, 69 AI targets'),('regression10','10 related regression crops, 5 AI targets')]:
        v=model_report['comparison'][key];x=v['baseline'];y=v['candidate'];rows.append(f"| {title} | {x['tp']} / {x['fp']} / {x['fn']} | {y['tp']} / {y['fp']} / {y['fn']} |")
    rows+=['',f"Negative-crop false positives on the regression panel: {model_report['comparison']['regression10']['baseline']['negative_fp']} → {model_report['comparison']['regression10']['candidate']['negative_fp']}. The predeclared model development criteria passed. Rice-fragment duplicate boxes and one small green-item miss remain on this panel.",'',
        '## Full-video pipeline check at the original labeled moments','',
        '```json',json.dumps(dict(baseline=a['training_moment_fit'],candidate=b['training_moment_fit']),indent=2),'```','',
        result['match_policy'],'','## Crouching coverage','',
        f"At six AI-reviewed main-shopper sentinels, raw person detection matched {coverage['matched_frames']['640']}/6 at input 640 and {coverage['matched_frames']['960']}/6 at input 960. This is selected-case coverage, not full-video recall.",
        f"Full-pipeline search windows covered the defined lower-body proxy point in {a['lower_body_search_coverage']['matched']}/6 baseline cases and {b['lower_body_search_coverage']['matched']}/6 candidate cases. The proxy is not a ground-truth hand position or proof that a product is detectable.",'',
        '## Per-video diagnostics','',
        '| Video | Frames | Frames with people (old → new) | Longest person track detections (old → new) |','|---|---:|---:|---:|']
    for x,y in zip(a['clips'],b['clips']):rows.append(f"| {Path(x['source']).name} | {x['frames']} | {x['person_frames']} → {y['person_frames']} | {x['longest_person_track_frames']} → {y['longest_person_track_frames']} |")
    rows+=['','Track counts and longest spans are diagnostics, not scored identity correctness. Products can still disappear, duplicate or be confused with scene objects. Short context memory can drift during camera/person motion. Ownership, pickup/return/placement recognition and alerts are not implemented.','',
        'Source MOV reported-versus-decoded frame differences remain recorded in each run. Output videos contain all frames returned by sequential decoding, at nominal constant FPS without audio. Exact event timing is not yet established.','',
        '## Scope','',result['limitation'],'',
        f"Candidate model: `{model_report['candidate']}`.",f"Candidate videos: `{candidate_run.relative_to(ROOT)}`.",
        'See [the comparison gallery](index.html), [machine-readable results](comparison.json) and the frozen experiment plan under outputs/experiments/real_held_products_corrections_v3.']
    (OUT/'report.md').write_text('\n'.join(rows)+'\n')
    cases=[('IMG_1467',760),('IMG_1468',1562),('IMG_1469',267),('IMG_1471',1580)]
    cards=[]
    for name,frame in cases:
        old='../'+str(baseline_run.relative_to(ROOT/'outputs'))+f'/{name}/frame_{frame:06d}.jpg'
        new='../'+str(candidate_run.relative_to(ROOT/'outputs'))+f'/{name}/frame_{frame:06d}.jpg'
        cards.append(f'<section><h2>{name}, frame {frame}</h2><p>Baseline / corrected candidate. Click for full size.</p><a href="{old}"><img src="{old}" width="900"></a><a href="{new}"><img src="{new}" width="900"></a></section>')
    candidate_link='../'+str(candidate_run.relative_to(ROOT/'outputs'))+'/index.html'
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real-store correction results</title><style>body{font:17px system-ui;background:#18212b;color:#eee;margin:24px}a{color:#9ce}img{max-width:48%;margin:4px}section{margin:32px 0}</style><h1>Real-store development correction experiment</h1><p>Related development footage only; no independent test accuracy established.</p><p><a href="'+candidate_link+'">All five corrected videos</a> · <a href="report.md">Results report</a> · <a href="../experiments/real_held_products_corrections_v3/index.html">Fixed crop comparisons</a> · <a href="../real_product_corrections/index.html">Reviewed annotations</a></p>'+''.join(cards))
    print(json.dumps(dict(baseline=a['training_moment_fit'],candidate=b['training_moment_fit'],search_coverage=dict(baseline=a['lower_body_search_coverage']['matched'],candidate=b['lower_body_search_coverage']['matched'])),indent=2))


if __name__=='__main__':main()
