"""Build the expanded carried-product dataset without overwriting earlier labels."""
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
    parser.add_argument('--destination',type=Path,default=ROOT/'data/retail/aisle_products_v3_audited')
    args = parser.parse_args()
    source = ROOT / 'data/retail/aisle_products_v2'
    destination = args.destination.resolve()
    validate(source)
    annotation_path = ROOT / 'scripts/annotations/aisle_v3_annotations.json'
    annotations = json.loads(annotation_path.read_text())
    shutil.copytree(source, destination)
    rows = json.loads((destination / 'frames.json').read_text())
    correction = next(row for row in rows if Path(row['image']).name == '14_1_f001486.jpg')
    x1,y1,x2,y2 = 558,114,599,155
    correction['boxes'] = [[(x1+x2)/1840,(y1+y2)/700,(x2-x1)/920,(y2-y1)/350]]
    correction['annotation_note'] = 'Corrected displaced inherited box after raw adjacent-frame review; visible package below shoe'
    (destination/'labels/train/14_1_f001486.txt').write_text('0 '+' '.join(f'{v:.10f}' for v in correction['boxes'][0])+'\n')
    for item in annotations['rows']:
        if item['excluded']:
            continue
        assert item['group'] in {'17', '18', '19', '21'}
        assert item['split'] == ('val' if item['group'] == '19' else 'train')
        cap = cv2.VideoCapture(str(ROOT / item['source']))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, item['frame'])
            ok, image = cap.read()
            assert ok and image.shape[:2] == (680, 920)
        finally:
            cap.release()
        filename = f"{item['group']}_1_f{item['frame']:06}.jpg"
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
    for cache in (destination / 'labels').glob('*.cache'):
        cache.unlink()
    (destination / 'frames.json').write_text(json.dumps(rows, indent=2) + '\n')
    (destination / 'data.yaml').write_text(yaml.safe_dump(dict(
        path=str(destination), train='images/train', val='images/val',
        test='images/test', names={0:'product'}), sort_keys=False))
    audit = dict(annotation_sha256=hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
                 corrected_inherited_image='images/train/14_1_f001486.jpg',
                 corrected_visible_xyxy=[558,114,599,155],
                 reserved_group='20', reserved_group_policy='All takes withheld from training and selection',
                 excluded=[r for r in annotations['rows'] if r['excluded']],
                 annotations='AI visual review; independent human audit pending',
                 splits=validate(destination))
    (destination / 'v3_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit['splits'], indent=2))


if __name__ == '__main__':
    main()
