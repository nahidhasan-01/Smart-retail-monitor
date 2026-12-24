"""Build reviewed product/empty-hand correction crops without changing old evidence."""
import json
import shutil
from pathlib import Path

import cv2

from run_real_store_videos import sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/retail/hand_handle_correction_v1'
BASE = ROOT / 'data/retail/held_product_overlap_v3'
REVIEW = ROOT / 'scripts/annotations/test_hand_handle_corrections_v1.json'
PREDICTIONS = ROOT / 'outputs/sigmoix_test_demo_v1/detections.json'
TRAIN_FRAMES = set(range(6, 240, 12))
CHECK_FRAMES = {0, 12, 24, 36, 48, 72, 96, 120, 144, 168, 192, 204, 216, 239}


def crop_labels(boxes, bounds):
    """Skip the entire window when a reviewed target is cut by its boundary."""
    a, b, c, d = bounds
    local = []
    for x1, y1, x2, y2 in boxes:
        if min(c, x2) <= max(a, x1) or min(d, y2) <= max(b, y1):
            continue
        if not (a <= x1 < x2 <= c and b <= y1 < y2 <= d):
            return None
        local.append([(x1 + x2 - 2 * a) / 960,
                      (y1 + y2 - 2 * b) / 960,
                      (x2 - x1) / 480, (y2 - y1) / 480])
    return local


def main():
    if DATA.exists():
        raise ValueError('Refusing to overwrite correction data')
    review = json.loads(REVIEW.read_text())
    source = ROOT / review['source']
    if sha(source) != review['source_sha256']:
        raise ValueError('Reviewed source hash differs')
    if review['human_verified'] or review['coordinate_system'] != '1280x720 xyxy':
        raise ValueError('Expected provisional AI full-frame reference boxes')
    rows = review['frames']
    if len({r['frame'] for r in rows}) != len(rows):
        raise ValueError('Duplicate reviewed frames')
    if {r['frame'] for r in rows if r['role'] == 'training'} != TRAIN_FRAMES:
        raise ValueError('Training candidate frame list differs')
    if {r['frame'] for r in rows if r['role'] == 'development_check'} != {12,24,36,204}:
        raise ValueError('Additional development frame list differs')
    for r in rows:
        if r['status'] not in ('accepted', 'uncertain'):
            raise ValueError('Unreviewed frame')
        for box in r['boxes']:
            x1,y1,x2,y2 = box
            if not (0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720):
                raise ValueError('Invalid reviewed full-frame box')
    saved = json.loads(PREDICTIONS.read_text())
    if (saved['width'],saved['height'],saved['total_frames']) != (1280,720,240):
        raise ValueError('Unexpected source geometry')
    wanted = {r['frame'] for r in rows if r['role'] == 'training' and r['status'] == 'accepted'}
    raw = {}
    cap = cv2.VideoCapture(str(source))
    for n in range(240):
        ok, im = cap.read()
        if not ok:
            raise ValueError('Source stopped before expected frame')
        if n in wanted:
            raw[n] = im
    if cap.read()[0]:
        raise ValueError('Unexpected additional source frame')
    cap.release()
    DATA.mkdir(parents=True)
    shutil.copytree(BASE/'images', DATA/'images')
    shutil.copytree(BASE/'labels', DATA/'labels')
    training = json.loads((BASE/'frames.json').read_text())
    excluded = []
    for r in rows:
        if r['role'] != 'training':
            continue
        if r['frame'] in CHECK_FRAMES:
            raise ValueError('Development check entered training')
        if r['status'] != 'accepted':
            excluded.append(dict(frame=r['frame'],reason='Uncertain visual reference',note=r['note']))
            continue
        frame = raw[r['frame']]
        for index,bounds in enumerate(saved['frames'][r['frame']]['product_windows']):
            boxes = crop_labels(r['boxes'],bounds)
            if boxes is None:
                excluded.append(dict(frame=r['frame'],window=bounds,reason='Target crosses crop boundary'))
                continue
            a,b,c,d = bounds
            if c-a != 480 or d-b != 480:
                raise ValueError('Expected unchanged 480px runtime window')
            filename = f"test_f{r['frame']:04d}_window{index:02d}.jpg"
            image = 'images/development/'+filename
            target = DATA/image
            if not cv2.imwrite(str(target),frame[b:d,a:c],[cv2.IMWRITE_JPEG_QUALITY,97]):
                raise ValueError('Could not save crop')
            label = DATA/'labels/development'/Path(filename).with_suffix('.txt')
            label.write_text(''.join('0 '+' '.join(f'{v:.10f}' for v in box)+'\n' for box in boxes))
            training.append(dict(index=f"test_{r['frame']}_{index}",image=image,
                source=review['source'],source_sha256=review['source_sha256'],frame=r['frame'],
                time_seconds=r['frame']/24,group='supplied_Test_clip_development',split='development',
                width=480,height=480,crop_xyxy=bounds,boxes=boxes,image_sha256=sha(target),
                ai_reviewed=True,human_verified=False,annotation_note=r['note'],
                annotation_source=str(REVIEW.relative_to(ROOT))))
    if any(r['source']==review['source'] and r['frame'] in CHECK_FRAMES for r in training):
        raise ValueError('Exact development frame entered training')
    for r in training:
        image = DATA/r['image']
        label = DATA/Path(r['image'].replace('images/','labels/')).with_suffix('.txt')
        im = cv2.imread(str(image))
        if im is None or im.shape[:2] != (480,480):
            raise ValueError('Invalid training image')
        parsed = [list(map(float,s.split()[1:])) for s in label.read_text().splitlines()]
        if len(parsed)!=len(r['boxes']) or any(abs(x-y)>1e-8 for a,b in zip(parsed,r['boxes']) for x,y in zip(a,b)):
            raise ValueError('Saved YOLO labels differ from reviewed data')
    (DATA/'frames.json').write_text(json.dumps(training,indent=2))
    shutil.copy2(REVIEW, DATA/'correction_review.json')
    new = [r for r in training if r['source'] == review['source']]
    manifest = dict(base_dataset=str(BASE.relative_to(ROOT)),base_frames_sha256=sha(BASE/'frames.json'),
        correction_review_sha256=sha(REVIEW),source_sha256=sha(source),
        recorded_windows_sha256=sha(PREDICTIONS),training_images=len(training),
        product_boxes=sum(len(r['boxes']) for r in training),negative_images=sum(not r['boxes'] for r in training),
        added_test_crops=len(new),added_test_product_boxes=sum(len(r['boxes']) for r in new),
        added_test_negative_crops=sum(not r['boxes'] for r in new),excluded=excluded,
        exact_check_frames_excluded=sorted(CHECK_FRAMES),human_verified=False,independent_evaluation=False,
        scope='Corrected related phone data plus sampled supplied-clip development crops. Exact check frames excluded; neighboring frames and source sessions overlap. No independent accuracy.',
        files={str(p.relative_to(DATA)):sha(p) for p in sorted(DATA.rglob('*')) if p.is_file() and p.suffix!='.cache'})
    (DATA/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','excluded')},indent=2))


if __name__ == '__main__':
    main()
