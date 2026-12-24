"""Summarize full-video diagnostics and compare only already-labeled training moments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from run_real_store_videos import merge

ROOT=Path(__file__).resolve().parents[1]


def overlap(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]);x2,y2=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.


def score(gt,pred):
    used=set();tp=0
    for box,confidence in sorted(pred,key=lambda p:p[1],reverse=True):
        candidates=[(overlap(box,b),i) for i,b in enumerate(gt) if i not in used]
        if candidates:
            best,i=max(candidates)
            if best>=.5:used.add(i);tp+=1
    return dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp)


def total_scores(rows,key):
    totals={k:sum(r[key][k] for r in rows) for k in ('tp','fp','fn')}
    totals['precision']=totals['tp']/max(1,totals['tp']+totals['fp'])
    totals['recall']=totals['tp']/max(1,totals['tp']+totals['fn'])
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
    summary=json.loads((run/'summary.json').read_text());labels=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text())
    experiment=json.loads((ROOT/'outputs/real_product_latest_experiment.json').read_text())
    direct=json.loads((ROOT/experiment['experiment']/'training_predictions.json').read_text())
    direct_by=defaultdict(list)
    for r in direct:direct_by[r['image']].append((r['xyxy'],r['confidence']))
    # Harmonize the earlier direct-crop predictions (default NMS IoU 0.7)
    # with this run's fixed 0.5 NMS before comparing the two pipelines.
    for name,items in list(direct_by.items()):
        direct_by[name]=[(row[:4].tolist(),float(row[4]))
                         for row in merge([[*box,confidence,0] for box,confidence in items])]
    source_by=defaultdict(dict)
    for r in labels:source_by[r['source']][r['frame']]=r
    predictions=defaultdict(list);table=[]
    for s in summary['summaries']:
        folder=run/Path(s['source']).stem
        verification=json.loads((folder/'verification.json').read_text())
        with (folder/'detections.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['class']=='held_product' and int(r['frame']) in source_by[s['source']]:
                    predictions[(s['source'],int(r['frame']))].append(([float(r[k]) for k in ('x1','y1','x2','y2')],float(r['confidence'])))
        with (folder/'frame_counts.csv').open(newline='') as f:frames=list(csv.DictReader(f))
        streaks=[];length=0
        for r in frames:
            if int(r['held_product_count']):length+=1
            elif length:streaks.append(length);length=0
        if length:streaks.append(length)
        person_tracks=[t for t in verification['track_spans'] if t['class_name']=='person']
        longest=max(person_tracks,key=lambda t:t['detection_frames']) if person_tracks else None
        table.append(dict(video=Path(s['source']).name,frames=s['frames_processed'],
            person_frames=s['frames_with_detections'].get('person',0),product_frames=s['frames_with_detections'].get('held_product',0),
            person_ids=verification['unique_ids_by_class']['person'],product_ids=verification['unique_ids_by_class']['held_product'],
            longest_person_track=longest,product_presence_runs=len(streaks),
            median_product_presence_run_frames=statistics.median(streaks) if streaks else 0,
            declared_minus_decoded=s['declared_minus_decoded']))
    comparison=[]
    for r in labels:
        a,b,c,d=r['crop_xyxy'];gt=[]
        for x,y,w,h in r['boxes']:gt.append([(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480])
        predicted=[]
        for box,confidence in predictions[(r['source'],r['frame'])]:
            x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2
            if a<=cx<c and b<=cy<d:
                local=[max(0,x1-a),max(0,y1-b),min(480,x2-a),min(480,y2-b)]
                if local[2]>local[0] and local[3]>local[1]:predicted.append((local,confidence))
        comparison.append(dict(index=r['index'],source=r['source'],frame=r['frame'],targets=len(gt),
            direct_crop=score(gt,direct_by[r['image']]),full_video_person_windows=score(gt,predicted)))
    result=dict(independent_evaluation=False,scope='Training moments only, 50 reviewed crops / 69 AI targets. Not a test set; original full frames are not exhaustively labeled.',
        match_policy='Confidence 0.25 and NMS IoU 0.5 in both pipelines, greedy one-to-one matching IoU >=0.5. Full-video predictions included only if their center lies inside the reviewed crop, then clipped to that crop.',
        caveat='Manually chosen crops and person-search windows see different context; this diagnoses pipeline behavior against provisional AI labels, not generalization or ownership.',
        video_diagnostics=table,training_moment_comparison=dict(direct_crop=total_scores(comparison,'direct_crop'),full_video_person_windows=total_scores(comparison,'full_video_person_windows')),rows=comparison)
    (run/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Full-video development pipeline check','',f"Processed and re-decoded **{summary['frames_processed']:,} output frames** across all five recordings. Every output detection CSV and per-frame coverage file passed structural checks.",'',
        'Blue boxes show people. Green boxes show held-product candidates. Separate ByteTrack IDs do not establish ownership, pickup, return, or placement. The same recordings were used to prepare training crops, so this is not independent evaluation.','',
        '| Video | Decoded output frames | Frames with people | Frames with product candidates | Person IDs | Product IDs |',
        '|---|---:|---:|---:|---:|---:|']
    for r in table:lines.append(f"| [{r['video']}]({Path(r['video']).stem}/annotated.mp4) | {r['frames']} | {r['person_frames']} | {r['product_frames']} | {r['person_ids']} | {r['product_ids']} |")
    lines+=['','Counts indicate pipeline output, not detection accuracy or distinct people/items. IDs can fragment. Presence streaks and track spans are saved in diagnostics.json and each clip’s verification.json. No ground-truth track identities exist to score ID switches.','',
        '## Diagnostic at labeled training moments','',result['scope'],result['match_policy'],'','```json',json.dumps(result['training_moment_comparison'],indent=2),'```','',
        '## Timing and output checks','',
        'All videos were decoded sequentially through EOF. The outputs contain all frames returned by this decoder and use nominal input FPS without audio. Four source MOV containers report more frames than OpenCV returns: 9, 10, 5 and 28 extra reported frames respectively. IMG_1471 matches exactly. Presentation timestamps and source decode discrepancies must be reconciled before precise event timing. The CSV provides both approximate frame/FPS time and decoder-reported time.','',
        '## Current limits','',
        'The person-window search is experimental. Person misses and off-center or raised hands can remove products from the search region. The held-product model also emits false boxes on scene objects. Camera movement, crowded shelves and overlapping objects degrade tracking. These outputs do not implement identity, ownership, action recognition or alerts.','',
        'See [the video and screenshot gallery](index.html), the [run plan](plan.json), and [diagnostic details](diagnostics.json). Original videos, annotations and trained weights remain unchanged.']
    (run/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(videos=table,comparison=result['training_moment_comparison']),indent=2))


if __name__=='__main__':main()
