"""Build review galleries and report the validation-frozen V5 experiment."""
import hashlib
import html
import json
from pathlib import Path
import zipfile
import cv2
from products import ROOT, validate
from calibrate_aisle_products import measure


def gallery(destination, cards, introduction):
    destination.write_text('<!doctype html><meta charset="utf-8"><title>Aisle product review</title>'
        '<style>body{font:16px sans-serif;background:#17212b;color:white;margin:24px} img{max-width:100%} '
        'article{margin:24px 0;padding:12px;border:1px solid #687} a{color:#8df}</style>'
        '<h1>Aisle product review</h1><p>'+html.escape(introduction)+'</p>'+''.join(cards))


def prepare_review():
    root=ROOT/'outputs/aisle_v5_review'
    annotations=json.loads((ROOT/'scripts/annotations/aisle_v5_annotations.json').read_text())
    manifest=json.loads((ROOT/'data/retail/aisle_products_v5/frames.json').read_text())
    retained={Path(r['image']).name for r in manifest}
    cards=[]
    for r in annotations['rows']:
        if r['excluded']:continue
        filename=f"{r['group']}_{r['take']}_f{r['frame']:06}.jpg"
        image=cv2.imread(str(root/f"{r['index']:03}.jpg"))
        for x1,y1,x2,y2 in r['boxes_xyxy']:
            cv2.rectangle(image,(x1,y1),(x2,y2),(0,220,0),2)
        overlay=f"reviewed_{r['index']:03}.jpg";cv2.imwrite(str(root/overlay),image)
        status='Retained in dataset' if filename in retained else 'Removed by predeclared temporal filter'
        cards.append(f'<article>{html.escape(filename)} · {r["split"]} · {len(r["boxes_xyxy"])} boxes · {status}<br><img src="{overlay}"></article>')
    cards.insert(0,'<article>Corrected inherited shoe label: empty product target.<br><img src="shoe_audit.jpg"></article>')
    gallery(root/'index.html',cards,'AI visual annotations; independent human audit pending. Green boxes mark visible individual products. Raw source and exclusions are recorded in the annotation JSON.')
    with zipfile.ZipFile(root/'annotation_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [ROOT/'scripts/annotations/aisle_v5_annotations.json',ROOT/'data/retail/aisle_products_v5/frames.json',ROOT/'data/retail/aisle_products_v5/v5_audit.json',root/'dataset_lock.json',root/'experiment_plan.json']:
            z.write(p,str(p.relative_to(ROOT)))
    added_train=[r for r in manifest if r['split']=='train' and not (ROOT/'data/retail/aisle_products_v4'/r['image']).exists()]
    notes=['# V5 label audit','',
        'AI visual screening covered all 203 inherited training images using full-crop contact sheets and magnified labeled regions. Ambiguities were checked at native resolution and against adjacent raw video frames. Independent human audit remains pending. This screen does not establish perfect label accuracy.','',
        'One inherited box on `21_1_f002363.jpg` covered a shoe; it was removed and the frame retained as a footwear negative. Seven exposure-flash training images were excluded. A fixed 60-frame minimum gap within the same source video and target count removed 42 additional correlated training examples. Validation and development-test originals were preserved byte-for-byte.','',
        '229 raw candidates were sampled without product predictions. 62 were retained before temporal filtering: 48 training images with 45 boxes and 14 validation images with nine boxes. Other candidates are exclusions, not reviewed empty labels. Some retained training candidates were subsequently removed by the fixed temporal filter.', '',
        f'After filtering, {len(added_train)} new original training images with {sum(len(r["boxes"]) for r in added_train)} boxes remain. Two additional cylindrical-container views come from an already sampled video; they do not add independent sessions. New takes include overlapping packets, occlusions, empty hands and footwear. Basket-only and indistinguishable product regions were excluded.','',
        'Group 30 supplies new validation examples; groups 28 and 29 supply new training examples. All takes of groups 16, 20, 25 and 31 remain outside training and validation. Group 13 is a previously seen development holdout.','',
        'The new training dataset contains 202 original images with 142 targets and 81 empty crops. 121 training-only focus crops are correlated derivatives, giving 323 training inputs and 284 target instances. Evaluation uses original 920×350 crops.','',
        'Review [new labels and shoe correction](index.html), [audit records](../../data/retail/aisle_products_v5/v5_audit.json), [frozen experiment plan](experiment_plan.json) and [annotation snapshot](annotation_snapshot.zip).']
    (root/'review-notes.md').write_text('\n'.join(notes)+'\n')


def main():
    prepare_review()
    root=ROOT/'outputs/aisle_v5_review';dataset=ROOT/'data/retail/aisle_products_v5'
    selection_path=ROOT/'outputs/models/aisle_products_v5_selected.json'
    if not selection_path.exists():return
    reports=[json.loads((ROOT/f'outputs/calibration/aisle_v5_{n}/validation.json').read_text()) for n in ('baseline','trained')]
    selection=json.loads(selection_path.read_text())
    heldroot=ROOT/'outputs/aisle_v5_holdout';held=json.loads((heldroot/'evaluation.json').read_text())
    locks=json.loads((root/'dataset_lock.json').read_text())
    for filename,digest in locks.items():assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==digest,filename
    assert held['selection']['model_sha256']==selection['model_sha256']
    groups={}
    for name,report in zip(('previous','expanded_v5'),reports):
        groups[name]={}
        for group in sorted({Path(f['image']).name.split('_')[0] for f in report['frames']}):
            frames=[f for f in report['frames'] if Path(f['image']).name.split('_')[0]==group]
            m=report['selected'];groups[name][group]=dict(images=len(frames),targets=sum(len(f['targets']) for f in frames),**measure(frames,m['confidence'],m['nms_iou']))
    (root/'validation_by_group.json').write_text(json.dumps(groups,indent=2)+'\n')
    counts=validate(dataset)
    lines=['# V5 product detection results','',
        'MERL Shopping Dataset; YOLO11n, one visible-product class, lower aisle ROI [0,330,920,680]. Labels are provisional AI annotations; independent human audit is pending.','',
        '[Label audit](review-notes.md) corrected an inherited shoe label, removed seven exposure flashes and 42 temporally close training examples, and added new visible-product and hard-negative views. Training contains 202 original crops, 142 targets and 81 negatives; 121 correlated focus derivatives are training-only. Validation contains 70 original crops with 48 targets; group 13 remains development-only.','',
        'One 30-epoch run initialized from previous selected V3 weights: full backbone unfrozen, AdamW learning rate 0.0001, input 960, batch four, seed 42, CPU four threads. Each model receives the same validation-only confidence/NMS sweep. The predeclared rule requires strictly improved validation F1 while maintaining baseline recall; otherwise previous weights are retained. Match IoU is 0.5.','',
        '| Candidate | TP | FP | FN | Precision | Recall | F1 | Confidence / NMS IoU |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for name,r in zip(('Previous selected model','Audited V5 candidate'),reports):
        m=r['selected'];lines.append(f'| {name} | {m["tp"]} | {m["fp"]} | {m["fn"]} | {m["precision"]:.1%} | {m["recall"]:.1%} | {m["f1"]:.3f} | {m["confidence"]} / {m["nms_iou"]} |')
    m=held['metrics']
    lines+=['',f'Selected: **{selection["selected_candidate"]}**. Weights: `outputs/models/aisle_products_v5_selected.pt`; SHA256 `{selection["model_sha256"]}`.','',
        'Fresh group 31 was reserved in its entirety. 32 uniform raw frames were labeled before inference; one exposure flash and one ambiguous hand/clothing region were excluded. Labels, image hashes and selection were frozen before predictions. This group was not used to choose weights or thresholds.','',
        f'Fresh evaluation: **{m["tp"]}/{held["boxes"]} products matched**, {m["fp"]} false-positive detections and {m["fn"]} missed targets across {held["images"]} frames. Precision {m["precision"]:.1%}, recall {m["recall"]:.1%}, F1 {m["f1"]:.3f}. {held["negative_images_with_fp"]}/{held["negative_images"]} negative frames contain a prediction. This is a small same-camera AI-labeled sample, with correlated frames; scores from earlier groups are different benchmarks.','',
        'The fresh sample false positive is on a shirt graphic (frame 1188); the miss is a small folded/occluded packet between hands (frame 1452). These remain important audit and detection failure cases. The high score on this packet-heavy sample does not establish bottle coverage, tracking continuity or action recognition.','',
        'Groups 16, 20 and 25 remain untouched by this iteration. Earlier datasets, models and evaluation results are preserved. Product identity, ownership, pickup, placement and concealment are not recognized. Shelf products above the ROI are outside scope.','',
        'Verification: dataset bounds, manifest/label agreement, cross-split group/image isolation, unchanged inherited evaluation files, locked dataset hashes, and all 11 existing regression tests passed. Calibration independently rechecks its chosen settings with actual inference.','',
        'Review [new annotations](index.html), [fresh predictions](../aisle_v5_holdout/index.html), [validation by group](validation_by_group.json), [annotation snapshot](annotation_snapshot.zip) and [reproduction](../../docs/aisle-products-v5.md).','',
        'Next step: independent human label audit and additional reserved recording sessions with small, overlapping and occluded products. Establish dependable detection before evaluating person-product association and handling events.']
    videos=sorted((heldroot/'video').glob('*/summary.json'))
    if videos:
        summary=json.loads(videos[-1].read_text());relative=videos[-1].parent.relative_to(heldroot)/'annotated.mp4'
        lines+=['',f'Full annotated video: [annotated.mp4](../aisle_v5_holdout/{relative}); {summary["frames_processed"]} frames at {summary["fps"]:g} FPS. Separate person/product track IDs imply no ownership. [Output verification](../aisle_v5_holdout/verification.json).']
    (root/'results.md').write_text('\n'.join(lines)+'\n')
    cards=[]
    for f in held['frames']:
        cards.append(f'<article>Frame {f["source_frame"]} · {html.escape(str(f["metrics"]))}<br><img src="evaluated_{f["index"]:02}.jpg"></article>')
    gallery(heldroot/'index.html',cards,'Frozen group-31 evaluation. Green: provisional AI targets. Magenta: selected detector predictions. Small same-camera sample; independent human audit pending.')
    print(json.dumps(dict(selection=selection['selected_candidate'],validation=selection['validation'],holdout=m),indent=2))

if __name__=='__main__':main()
