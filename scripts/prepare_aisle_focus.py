"""Add deterministic training-only close views; preserve original evaluation images."""
import json
import argparse
from pathlib import Path
import shutil

import cv2
import yaml

from products import ROOT, validate


def crop_boxes(boxes, window, width, height):
    left, top, right, bottom = window
    result = []
    for x, y, w, h in boxes:
        x1, y1 = (x-w/2)*width, (y-h/2)*height
        x2, y2 = (x+w/2)*width, (y+h/2)*height
        a, b, c, d = max(x1,left), max(y1,top), min(x2,right), min(y2,bottom)
        if c-a >= 2 and d-b >= 2:
            result.append([(a+c-2*left)/(2*(right-left)),
                           (b+d-2*top)/(2*(bottom-top)),
                           (c-a)/(right-left), (d-b)/(bottom-top)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'data/retail/aisle_products_v3_audited')
    parser.add_argument('--destination',type=Path,default=ROOT/'data/retail/aisle_products_v3_audited_focus')
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    validate(source)
    shutil.copytree(source, destination)
    rows = json.loads((source / 'frames.json').read_text())
    additions = []
    for row in rows:
        if row['split'] != 'train' or not row['boxes']:
            continue
        # Center one 320x320 view on the mean labeled item location.
        cx = sum(box[0]*row['width'] for box in row['boxes']) / len(row['boxes'])
        cy = sum(box[1]*row['height'] for box in row['boxes']) / len(row['boxes'])
        left = max(0, min(row['width']-320, round(cx)-160))
        top = max(0, min(row['height']-320, round(cy)-160))
        window = [left, top, left+320, top+320]
        boxes = crop_boxes(row['boxes'], window, row['width'], row['height'])
        if not boxes:
            continue
        image = cv2.imread(str(source / row['image']))
        stem = Path(row['image']).stem + '_focus'
        relative = f'images/train/{stem}.jpg'
        assert cv2.imwrite(str(destination / relative), image[top:top+320,left:left+320])
        (destination / f'labels/train/{stem}.txt').write_text(''.join(
            '0 ' + ' '.join(f'{v:.10f}' for v in box) + '\n' for box in boxes))
        record = dict(row, image=relative, width=320, height=320, boxes=boxes,
                      parent_image=row['image'], parent_crop_xyxy=window,
                      annotation_note='Deterministic derivative of reviewed training labels; not an independent example')
        additions.append(record)
    rows.extend(additions)
    for cache in (destination / 'labels').glob('*.cache'):
        cache.unlink()
    (destination / 'frames.json').write_text(json.dumps(rows, indent=2) + '\n')
    (destination / 'data.yaml').write_text(yaml.safe_dump(dict(
        path=str(destination), train='images/train', val='images/val',
        test='images/test', names={0:'product'}), sort_keys=False))
    print(json.dumps(dict(derived_training_crops=len(additions),splits=validate(destination)),indent=2))


if __name__ == '__main__':
    main()
