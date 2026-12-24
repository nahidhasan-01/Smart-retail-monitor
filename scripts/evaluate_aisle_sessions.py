"""Evaluate frozen multi-session raw annotations using fixed selected V5 settings."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter
import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from products import ROOT
from calibrate_aisle_products import measure
from evaluate_aisle_products import iou


def checksum(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def matched_targets(frame):
    matched=set()
    for index in np.argsort(-np.asarray(frame['scores']),kind='stable'):
        candidates=[(iou(np.asarray(frame['boxes'][index]),np.asarray(target)),j) for j,target in enumerate(frame['targets']) if j not in matched]
        overlap,j=max(candidates,default=(0,-1))
        if overlap>=.5:matched.add(j)
    return matched


def verify_locks(root,plan):
    lock=json.loads((root/'annotation_lock.json').read_text())
    assert checksum(root/'annotations.json')==lock['annotation_sha256']
    assert checksum(root/'sources.json')==lock['sources_sha256']
    assert checksum(root/'evaluation_plan.json')==lock['plan_sha256']
    for name,digest in lock['sample_sha256'].items():assert checksum(root/name)==digest,name
    model=Path(plan['exported_model']);assert checksum(model)==plan['model_sha256']
    rows=json.loads((ROOT/'data/retail/aisle_products_v6/frames.json').read_text());assert not set(plan['groups']) & {str(r['group']) for r in rows}
    # All historical original retail manifests must also exclude these groups.
    for manifest in (ROOT/'data/retail').glob('*/frames.json'):
        assert not set(plan['groups']) & {str(r.get('group')) for r in json.loads(manifest.read_text())},str(manifest)
    return lock


def evaluate(root,plan):
    if (root/'evaluation.json').exists():raise ValueError('Evaluation already exists; refuse to replace frozen results')
    lock=verify_locks(root,plan);labels=json.loads((root/'annotations.json').read_text())
    frozen=dict(model=plan['exported_model'],model_sha256=plan['model_sha256'],confidence=plan['confidence'],nms_iou=plan['nms_iou'],imgsz=plan['imgsz'],annotation_sha256=lock['annotation_sha256'],plan_sha256=lock['plan_sha256'],selection='Existing V5 selection, fixed before new-session inference')
    dump(root/'frozen_selection.json',frozen)
    torch.set_num_threads(4);model=YOLO(plan['exported_model']);assert model.names=={0:'product'}
    frames=[]
    for row in labels['rows']:
        if row['excluded']:continue
        assert row['reviewed'] is True
        for x1,y1,x2,y2 in row['boxes_xyxy']:assert 0<=x1<x2<=920 and 0<=y1<y2<=350
        result=model.predict(str(root/row['image']),conf=frozen['confidence'],iou=frozen['nms_iou'],imgsz=frozen['imgsz'],device='cpu',verbose=False)[0]
        frame=dict(index=row['index'],group=row['group'],source_frame=row['frame'],targets=row['boxes_xyxy'],boxes=result.boxes.xyxy.cpu().tolist(),scores=result.boxes.conf.cpu().tolist(),appearance_tags=row['appearance_tags'])
        frame['metrics']=measure([frame],frozen['confidence'],1.0);frame['matched_target_indices']=sorted(matched_targets(frame));frames.append(frame)
        im=cv2.imread(str(root/row['image']))
        for color,boxes in [((0,220,0),frame['targets']),((255,0,255),frame['boxes'])]:
            for x1,y1,x2,y2 in boxes:cv2.rectangle(im,(round(x1),round(y1)),(round(x2),round(y2)),color,2)
        cv2.imwrite(str(root/f"evaluated_{row['index']:02}.jpg"),im)
    def metrics(fs):
        m=measure(fs,frozen['confidence'],1.0);m['nms_iou']=frozen['nms_iou'];return m
    groups={g:dict(images=len([f for f in frames if f['group']==g]),targets=sum(len(f['targets']) for f in frames if f['group']==g),metrics=metrics([f for f in frames if f['group']==g])) for g in plan['groups']}
    slices={}
    for tag in ['cylindrical','small_or_clipped','multiple_products']:
        targets=matched=0
        for f in frames:
            for j,b in enumerate(f['targets']):
                include=(tag=='cylindrical' and 'cylindrical' in f['appearance_tags'] and j==0) or (tag=='small_or_clipped' and ((b[2]-b[0])*(b[3]-b[1])<1000 or b[1]==0)) or (tag=='multiple_products' and len(f['targets'])>1)
                if include:targets+=1;matched+=j in f['matched_target_indices']
        slices[tag]=dict(targets=targets,matched=matched,recall=matched/targets if targets else None)
    negatives=[f for f in frames if not f['targets']]
    report=dict(selection=frozen,label_status=labels['label_status'],groups=groups,images=len(frames),targets=sum(len(f['targets']) for f in frames),metrics=metrics(frames),negative_images=len(negatives),negative_images_with_fp=sum(bool(f['boxes']) for f in negatives),target_slices=slices,exclusions=[r for r in labels['rows'] if r['excluded']],frames=frames,limitations='Small same-camera provisional AI-labeled sample; five ambiguous hard frames excluded; not newly staged footage or human-certified benchmark; no action/association evaluation')
    dump(root/'evaluation.json',report);verify_locks(root,plan);print(json.dumps({k:report[k] for k in ['images','targets','metrics','groups','target_slices']},indent=2),flush=True)
    with (root/'human_review.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow(['index','source','source_frame','annotation_status','reviewer_name','human_status','correction_note'])
        for r in labels['rows']:writer.writerow([r['index'],r['source'],r['frame'],'excluded' if r['excluded'] else f"{len(r['boxes_xyxy'])} target(s)",'','pending',''])


def render_and_verify(root,plan):
    outputs=[]
    source_rows=json.loads((root/'sources.json').read_text())
    for group in plan['groups']:
        row=next(r for r in source_rows if r['group']==group);directory=root/'video'/f'group{group}'
        assert not list(directory.glob('*/summary.json')),'Full output already exists; refuse duplicate export'
        cmd=[sys.executable,str(ROOT/'scripts/run_aisle_video.py'),str(ROOT/row['source']),'--model',plan['exported_model'],'--product-conf',str(plan['confidence']),'--product-iou',str(plan['nms_iou']),'--imgsz',str(plan['imgsz']),'--output',str(directory)]
        with (root/f'video_group{group}.log').open('w') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        paths=list(directory.glob('*/summary.json'));assert len(paths)==1;run=paths[0].parent;summary=json.loads(paths[0].read_text());expected=row['total_frames']
        assert summary['frames_processed']==summary['source_frames']==expected
        assert summary['product_confidence']==plan['confidence'] and summary['product_nms_iou']==plan['nms_iou'] and summary['product_imgsz']==plan['imgsz']
        assert checksum(Path(summary['product_model']))==plan['model_sha256']
        cap=cv2.VideoCapture(str(run/'annotated.mp4'));assert cap.isOpened();assert cap.get(cv2.CAP_PROP_FPS)==row['fps'];count=0
        while True:
            ok,im=cap.read()
            if not ok:break
            assert im.shape[:2]==(680,920);count+=1
        cap.release();assert count==expected
        counts=Counter()
        with (run/'detections.csv').open() as file:
            for r in csv.DictReader(file):
                f=int(r['frame']);t=float(r['time_seconds']);c=float(r['confidence']);x1,y1,x2,y2=[float(r[k]) for k in ['x1','y1','x2','y2']]
                assert all(math.isfinite(v) for v in [t,c,x1,y1,x2,y2])
                assert 0<=f<expected and abs(t-f/row['fps'])<.0001 and 0<=c<=1
                assert 0<=x1<=x2<=920 and 0<=y1<=y2<=680 and r['class'] in ['person','product']
                if r['class']=='product':assert y1>=330
                counts[r['class']]+=1
        assert dict(counts)==summary['detections_by_class']
        outputs.append(dict(group=group,video=str((run/'annotated.mp4').relative_to(ROOT)),frames_decoded=count,fps=row['fps'],dimensions=[920,680],detections_by_class=dict(counts),status='passed'))
        dump(root/'video_verification.json',dict(videos=outputs,model_sha256=plan['model_sha256'],annotation_lock='unchanged',status='passed' if len(outputs)==len(plan['groups']) else 'in_progress'))
        verify_locks(root,plan);print(f'Group {group}: all {count} output frames verified',flush=True)


def report(root,plan):
    data=json.loads((root/'evaluation.json').read_text());labels=json.loads((root/'annotations.json').read_text());cards=[];by_index={f['index']:f for f in data['frames']}
    for r in labels['rows']:
        f=by_index.get(r['index']);status='EXCLUDED: '+r['note'] if r['excluded'] else f"Targets {len(r['boxes_xyxy'])}; TP {f['metrics']['tp']}, FP {f['metrics']['fp']}, FN {f['metrics']['fn']}"
        image=r['image'] if r['excluded'] else f"evaluated_{r['index']:02}.jpg"
        cards.append(f'<article><h3>Group {r["group"]}, frame {r["frame"]} · sample {r["index"]}</h3><p>{html.escape(status)}</p><p>{html.escape(r["note"])}</p><a href="{image}"><img loading="lazy" src="{image}" width="920" height="350"></a></article>')
    video_links=[]
    if (root/'video_verification.json').exists():
        for v in json.loads((root/'video_verification.json').read_text())['videos']:
            relative=Path(v['video']).relative_to(root.relative_to(ROOT));video_links.append(f'<a href="{relative}">Group {v["group"]} full video</a>')
    page='<!doctype html><meta charset="utf-8"><title>Reserved session evaluation</title><style>body{font:16px system-ui;background:#17212b;color:white;margin:24px;max-width:1100px}a{color:#8df}img{max-width:100%;height:auto}article{padding:12px;margin:20px 0;border:1px solid #678}</style><h1>Reserved session evaluation</h1><p>Green: provisional AI targets. Magenta: fixed V5 predictions. All 48 samples shown, including ten pre-inference exclusions. Human review pending.</p><p><a href="results.md">Results and limitations</a> · <a href="human_review.csv">Human review sheet</a> · <a href="../../docs/staged-evaluation-plan.md">New recording plan</a></p><p>'+' · '.join(video_links)+'</p>'+''.join(cards)
    (root/'index.html').write_text(page)
    m=data['metrics'];lines=['# Fixed-model evaluation across three reserved sessions','',
        'MERL Shopping Dataset groups 32, 33 and 34, first take of each. All takes remain reserved outside training/tuning. These are existing local same-camera recordings, not newly collected staged footage. Model: selected V5 YOLO11n product weights, confidence 0.25, NMS IoU 0.25, input 960, match IoU 0.5. Person/product association and handling actions are not evaluated.','',
        '16 uniform raw frames per session were sampled before predictions. All 48 were visually screened; normal frames inspected at native resolution and selected ambiguities checked against adjacent source frames. Five exposure flashes and five ambiguous overlap/blur frames were excluded before inference. Crops, labels, exclusions, model hash and fixed settings were locked before predictions. Labels are provisional AI annotations; independent human review remains pending.','',
        f'Across {data["images"]} usable frames: **{m["tp"]}/{data["targets"]} product targets matched**, {m["fp"]} false positives and {m["fn"]} misses. Precision {m["precision"]:.1%}, recall {m["recall"]:.1%}, F1 {m["f1"]:.3f}. {data["negative_images_with_fp"]}/{data["negative_images"]} negative frames had a prediction.','',
        '| Group | Frames | Targets | TP | FP | FN | Recall | F1 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,r in data['groups'].items():
        v=r['metrics'];lines.append(f'| {g} | {r["images"]} | {r["targets"]} | {v["tp"]} | {v["fp"]} | {v["fn"]} | {v["recall"]:.1%} | {v["f1"]:.3f} |')
    lines+=['','Target slices use the same one-to-one matches; slices overlap and are descriptive, not separately optimized. Cylindrical appearance covers the first annotated bottle/can in each pre-tagged frame. Small/clipped means visible area below 1,000 crop pixels or touching the upper crop boundary.','', '| Slice | Matched / targets | Recall |','|---|---:|---:|']
    for tag,r in data['target_slices'].items():lines.append(f'| {tag} | {r["matched"]}/{r["targets"]} | {r["recall"]:.1%} |')
    lines+=['',
        'This result does not establish production readiness. The sample is small, frames are correlated, recordings share one camera, and difficult ambiguous crowded views were excluded. The recorded exclusion rate is 10/48 (20.8%), including 5/48 (10.4%) ambiguous hard views. Those require independent human adjudication; metrics cannot characterize their detection accuracy. Earlier group-31 scores use different samples and are not a before/after comparison.','',
        'No weights, training labels or thresholds were changed. These groups are now seen evaluation groups and must not be presented as untouched in future experiments. Reserve groups 35–41 for future final evaluation, subject to verifying they have not been used elsewhere.','',
        'Review [all annotations, predictions and exclusions](index.html), [exact per-frame results](evaluation.json), [frozen settings](frozen_selection.json), and [human review sheet](human_review.csv). Complete the [new staged recording plan](../../docs/staged-evaluation-plan.md) before claiming cross-camera or handling-event performance.','']
    if video_links:
        lines+=['Full videos:','']
        for v in json.loads((root/'video_verification.json').read_text())['videos']:
            relative=Path(v['video']).relative_to(root.relative_to(ROOT));lines.append(f'- [Group {v["group"]}]({relative}): {v["frames_decoded"]} frames, {v["fps"]:g} FPS, 920×680, all frames decoded and every detection row checked.')
        lines+=['','[Video verification](video_verification.json).']
    (root/'results.md').write_text('\n'.join(lines)+'\n');verify_locks(root,plan)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--render-videos',action='store_true');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    root=ROOT/'outputs/aisle_multisession_review';plan=json.loads((root/'evaluation_plan.json').read_text())
    if not args.report_only:evaluate(root,plan)
    if args.render_videos:render_and_verify(root,plan)
    report(root,plan)

if __name__=='__main__':main()
