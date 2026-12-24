"""Write the V4 validation comparison and frozen evaluation report."""
import hashlib
import json
from pathlib import Path

from products import ROOT, validate
from calibrate_aisle_products import measure


def main():
    dataset = ROOT / 'data/retail/aisle_products_v4'
    destination = ROOT / 'outputs/aisle_v4_review'
    reports = [json.loads((ROOT / f'outputs/calibration/aisle_v4_{name}/validation.json').read_text())
               for name in ('baseline', 'trained')]
    selection = json.loads((ROOT / 'outputs/models/aisle_products_v4_selected.json').read_text())
    held = json.loads((ROOT / 'outputs/aisle_v4_holdout/evaluation.json').read_text())
    assert held['selection']['model_sha256'] == selection['model_sha256']
    locks = json.loads((destination / 'dataset_lock.json').read_text())
    for filename, digest in locks.items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename
    groups = {}
    for name, report in zip(('previous', 'expanded_v4'), reports):
        groups[name] = {}
        for group in ('12', '19', '24'):
            frames = [f for f in report['frames']
                      if Path(f['image']).name.split('_')[0] == group]
            settings = report['selected']
            groups[name][group] = dict(images=len(frames),
                targets=sum(len(f['targets']) for f in frames),
                **measure(frames, settings['confidence'], settings['nms_iou']))
    (destination / 'validation_by_group.json').write_text(json.dumps(groups, indent=2) + '\n')
    counts = validate(dataset)
    lines = [
        '# V4 product detection results', '',
        'MERL Shopping Dataset; YOLO11n, one visible-product class, lower aisle ROI [0,330,920,680]. '
        'Annotations are provisional AI visual review; independent human audit is pending.', '',
        'Added 34 training frames with 29 boxes and 9 validation frames with 4 boxes. '
        'New examples include four bottle views (three temporally close) and four two-product frames. '
        'A targeted audit confirmed five questionable inherited training labels using adjacent raw frames. '
        'It does not establish correctness of all inherited labels.', '',
        f'Original training: {counts["train"]["images"]} images, {counts["train"]["boxes"]} targets, '
        f'{counts["train"]["negatives"]} negatives. Training-only focus views add 98 correlated derivatives. '
        f'Validation: {counts["val"]["images"]} images and {counts["val"]["boxes"]} targets.', '',
        'Training: 30 epochs, initialized from selected V3 weights, CPU four threads, '
        '960 input, batch four, AdamW lr 0.0003, freeze 10, seed 42. '
        'Each checkpoint uses its validation-only confidence/NMS calibration. '
        'Selection compares validation F1 at match IoU 0.5 and retains the previous model on a tie.', '',
        '| Candidate | TP | FP | FN | Precision | Recall | F1 | Confidence / NMS IoU |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    for name, report in zip(('Previous V3', 'Expanded V4'), reports):
        m = report['selected']
        lines.append(f'| {name} | {m["tp"]} | {m["fp"]} | {m["fn"]} | '
            f'{m["precision"]:.1%} | {m["recall"]:.1%} | {m["f1"]:.3f} | '
            f'{m["confidence"]} / {m["nms_iou"]} |')
    m = held['metrics']
    lines += ['', f'Selected: **{selection["selected_candidate"]}**. Export: '
        '`outputs/models/aisle_products_v4_selected.pt`. SHA256: '
        f'`{selection["model_sha256"]}`.', '',
        'Group 25 (all takes) was withheld from training and selection. '
        '32 uniform frames were sampled before predictions; two exposure flashes and '
        'two ambiguous occluded-product frames were excluded before inference. '
        'The decision, annotations and sample hashes were frozen before held-out inference.', '',
        f'Fresh group-25 result: **{m["tp"]}/{held["boxes"]} products matched**, '
        f'{m["fp"]} false positives, {m["fn"]} misses; '
        f'precision {m["precision"]:.1%}, recall {m["recall"]:.1%}, F1 {m["f1"]:.3f}. '
        f'{held["negative_images_with_fp"]}/{held["negative_images"]} negative frames had a prediction. '
        'This is a small same-camera, AI-labeled evaluation. It cannot be compared directly '
        'with earlier group-16 or group-20 scores because those use different samples.', '',
        'Groups 16 and 20 remain excluded from tuning. Earlier datasets, checkpoints and '
        'evaluation results are preserved. Group 13 remains a development holdout.', '',
        'Verification: dataset bounds, manifest/label agreement, cross-split group and image '
        'isolation, unchanged inherited evaluation files, locked dataset hashes, and 11 '
        'existing regression tests passed. Calibration verifies chosen settings through '
        'actual inference as well as its cached sweep.', '',
        'Review: [new annotations](index.html), [review notes](review-notes.md), '
        '[fresh evaluation](../aisle_v4_holdout/index.html), '
        '[validation by group](validation_by_group.json), '
        '[annotation snapshot](annotation_snapshot.zip).', '',
        'Next: independently audit labels and evaluate bottle/overlap coverage on additional '
        'reserved sessions. Once product detection is dependable, add person-product '
        'association and temporal handling-event evaluation. Current outputs do not '
        'recognize product identity, ownership, pickup, placement or theft.', '',
    ]
    videos = sorted((ROOT / 'outputs/aisle_v4_holdout/video').glob('*/summary.json'))
    if videos:
        summary = json.loads(videos[-1].read_text())
        video = videos[-1].parent / 'annotated.mp4'
        relative = '../aisle_v4_holdout/' + str(video.relative_to(ROOT / 'outputs/aisle_v4_holdout'))
        lines += [f'Full annotated video: [{video.name}]({relative}); '
                  f'{summary["frames_processed"]} frames at {summary["fps"]:g} FPS. '
                  'Person/product tracking uses separate namespaces and infers no ownership.', '']
    (destination / 'results.md').write_text('\n'.join(lines))
    print(json.dumps(dict(selection=selection['selected_candidate'], validation=selection['validation'],
                          holdout=m), indent=2))


if __name__ == '__main__':
    main()
