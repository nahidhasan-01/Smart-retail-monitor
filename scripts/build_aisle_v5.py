"""Build the v5 carried-product dataset without overwriting earlier labels."""
import hashlib
import json
import argparse
from pathlib import Path
import shutil

import cv2
import yaml

from products import ROOT, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT/'data/retail/aisle_products_v5')
    args = parser.parse_args()
    source = ROOT / 'data/retail/aisle_products_v4'
    destination = args.destination.resolve()
    validate(source)
    annotation_path = ROOT / 'scripts/annotations/aisle_v5_annotations.json'
    annotations = json.loads(annotation_path.read_text())
    shutil.copytree(source, destination)
    rows = json.loads((destination / 'frames.json').read_text())
    for item in annotations['rows']:
        if item['excluded']:
            continue
        assert item['group'] in {'18', '26', '28', '29', '30'}
        assert item['split'] == ('val' if item['group'] == '30' else 'train')
        cap = cv2.VideoCapture(str(ROOT / item['source']))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, item['frame'])
            ok, image = cap.read()
            assert ok and image.shape[:2] == (680, 920)
        finally:
            cap.release()
        filename = f"{item['group']}_{item['take']}_f{item['frame']:06}.jpg"
        relative = f"images/{item['split']}/{filename}"
        assert not (destination / relative).exists()
        assert cv2.imwrite(str(destination / relative), image[330:680],
                           [cv2.IMWRITE_JPEG_QUALITY, 95])
        boxes = []
        for x1, y1, x2, y2 in item['boxes_xyxy']:
            assert 0 <= x1 < x2 <= 920 and 0 <= y1 < y2 <= 350
            boxes.append([(x1+x2)/1840, (y1+y2)/700,
                          (x2-x1)/920, (y2-y1)/350])
        label = destination / 'labels' / item['split'] / (Path(filename).stem + '.txt')
        label.write_text(''.join('0 ' + ' '.join(f'{v:.10f}' for v in box) + '\n'
                                 for box in boxes))
        row = {k: item[k] for k in ['group', 'split', 'frame', 'source',
                                   'time_seconds', 'reviewed', 'reviewer']}
        row.update(image=relative, width=920, height=350, crop_xyxy=[0,330,920,680], boxes=boxes,
                   annotation_note=item.get('note', ''))
        rows.append(row)
    removed = []
    for correction in annotations['training_corrections']:
        row = next(r for r in rows if r['image'] == correction['image'])
        assert row['split'] == 'train' and not correction['boxes_xyxy']
        row['boxes'] = []
        row['annotation_note'] = correction['reason']
        label = Path(row['image'].replace('images/', 'labels/')).with_suffix('.txt')
        (destination / label).write_text('')
    excluded = {r['image']:r['reason'] for r in annotations['training_exclusions']}
    retained = []
    for row in rows:
        if row['image'] in excluded:
            assert row['split'] == 'train'
            removed.append(dict(image=row['image'], reason=excluded[row['image']]))
        else:
            retained.append(row)
    rows = retained
    recent = {}
    retained = []
    for row in sorted(rows, key=lambda r:(r['split'],r['source'],r['frame'])):
        key = (row['source'],len(row['boxes']))
        if row['split'] == 'train':
            previous = recent.get(key)
            if previous and row['frame']-previous['frame'] < annotations['temporal_dedup']['min_frame_gap']:
                removed.append(dict(image=row['image'], reason='Training temporal near-duplicate with same label count', retained_reference=previous['image']))
                continue
            recent[key] = row
        retained.append(row)
    rows = retained
    for record in removed:
        (destination / record['image']).unlink()
        label = Path(record['image'].replace('images/', 'labels/')).with_suffix('.txt')
        (destination / label).unlink()
    for cache in (destination / 'labels').glob('*.cache'):
        cache.unlink()
    (destination / 'frames.json').write_text(json.dumps(rows, indent=2) + '\n')
    (destination / 'data.yaml').write_text(yaml.safe_dump(dict(
        path=str(destination), train='images/train', val='images/val',
        test='images/test', names={0:'product'}), sort_keys=False))
    assert not ({'16','20','25','31'} & {r['group'] for r in rows})
    for r in rows:
        if r['split'] in {'val','test'} and r['group'] != '30':
            assert (source/r['image']).read_bytes() == (destination/r['image']).read_bytes()
            lp = Path(r['image'].replace('images/', 'labels/')).with_suffix('.txt')
            assert (source/lp).read_bytes() == (destination/lp).read_bytes()
    audit = dict(annotation_sha256=hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
                 training_audit=annotations['training_audit'],
                 corrections=annotations['training_corrections'],
                 removed_training=removed,
                 temporal_dedup=annotations['temporal_dedup'],
                 reserved_groups=['16','20','25','31'], reserved_group_policy='All takes withheld from training and selection',
                 excluded=[r for r in annotations['rows'] if r['excluded']],
                 annotations='AI visual review; independent human audit pending',
                 splits=validate(destination))
    (destination / 'v5_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit['splits'], indent=2))


if __name__ == '__main__':
    main()
