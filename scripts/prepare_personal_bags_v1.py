"""Freeze an AI-labelled bag development dataset with explicit source-group boundaries."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import yaml
from PIL import Image, ImageDraw
import ultralytics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/retail/personal_bags_v1'
OUT = ROOT / 'outputs/personal_bags_v1'
BAG_IDS = {24, 26, 28}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_manifest(rows):
    ids, image_hashes, groups = set(), {}, {}
    for r in rows:
        if r['id'] in ids:
            raise ValueError('Duplicate record')
        ids.add(r['id'])
        if r['group'] in groups and groups[r['group']] != r['role']:
            raise ValueError('Related source group appears in both training and regression')
        groups[r['group']] = r['role']
        if r['image_sha256'] in image_hashes and image_hashes[r['image_sha256']] != r['role']:
            raise ValueError('Identical images cross training and regression')
        image_hashes[r['image_sha256']] = r['role']
        if r['annotation_origin'] == 'pending' or r['status'] not in ('ai_reviewed', 'public_annotation_retained'):
            raise ValueError('Unreviewed labels cannot enter this dataset')
        for box in r['boxes']:
            a, b, c, d = box['xyxy']
            if box['class_id'] not in BAG_IDS or not 0 <= a < c <= r['width'] or not 0 <= b < d <= r['height']:
                raise ValueError('Invalid bag geometry or class')
    return groups


def main():
    if (DATA / 'manifest.json').exists():
        raise ValueError('Refusing to overwrite frozen annotation data')
    annotations = json.loads((ROOT / 'scripts/annotations/personal_bags_v1.json').read_text())
    pending = json.loads((DATA / 'pending_frames.json').read_text())
    rows = []
    for name in annotations['table_bags']:
        selected = [r for r in pending if r['id'].startswith(name)]
        if len(selected) != 8:
            raise ValueError('Phone sampling changed')
        for i, original in enumerate(selected):
            row = dict(original)
            image = DATA / original['image']
            cropped = Image.open(image).crop(annotations['crop_xyxy'])
            target = Path('images/train') / (row['id'] + '.jpg')
            (DATA / target).parent.mkdir(parents=True, exist_ok=True)
            cropped.save(DATA / target, quality=97)
            boxes = [dict(class_id=26, xyxy=annotations['table_bags'][name][i], bag_type='handbag', instance='table_bag')]
            if name in annotations['backpacks']:
                boxes.append(dict(class_id=24, xyxy=annotations['backpacks'][name][i], bag_type='backpack', instance='worn_backpack'))
            row.update(raw_image=original['image'], raw_image_sha256=sha(image), image=str(target),
                       width=960, height=390, crop_xyxy=annotations['crop_xyxy'], boxes=boxes,
                       annotation_origin='ai_visual_review', status='ai_reviewed', reviewer='Codex')
            rows.append(row)
    for original in pending:
        if original['role'] == 'regression':
            rows.append(dict(original, annotation_origin='ai_visual_review', status='ai_reviewed',
                             reviewer='Codex', boxes=[], note='No visible personal bag in this full-frame sampled view.'))
    public = ROOT / 'data/external/coco128/coco128'
    images = {p.stem: p for p in (public / 'images/train2017').glob('*.jpg')}
    paired, orphan_labels = [], []
    for label in sorted((public / 'labels/train2017').glob('*.txt')):
        if label.stem not in images:
            orphan_labels.append(label.name)
            continue
        labels = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
        paired.append((label, [v for v in labels if int(v[0]) in BAG_IDS]))
    positives = [v for v in paired if v[1]]
    negative_candidates = [v for v in paired if not v[1]][:25]
    negatives = [v for v in negative_candidates if v[0].stem not in annotations['excluded_public_negative_ids']]
    for label, values in positives + negatives:
        index = next((i for i, x in enumerate(negatives) if x[0] == label), None)
        role = 'regression' if (label.stem in annotations['public_regression_positive_ids'] or (index is not None and index % 3 == 0)) else 'train'
        target = Path('images') / role / ('COCO_' + label.stem + '.jpg')
        (DATA / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(images[label.stem], DATA / target)
        image = cv2.imread(str(DATA / target))
        h, w = image.shape[:2]
        boxes = []
        for category, x, y, bw, bh in values:
            boxes.append(dict(class_id=int(category), xyxy=[max(0., (x-bw/2)*w), max(0., (y-bh/2)*h), min(float(w), (x+bw/2)*w), min(float(h), (y+bh/2)*h)], instance='public_bag'))
        rows.append(dict(id='COCO_' + label.stem, source=str(images[label.stem].relative_to(ROOT)),
                         source_sha256=sha(images[label.stem]), source_label=str(label.relative_to(ROOT)), source_label_sha256=sha(label),
                         image=str(target), width=w, height=h, boxes=boxes, role=role, group='COCO_image_' + label.stem,
                         annotation_origin='coco_public_annotation', status='public_annotation_retained', human_verified=False,
                         note='Public COCO train2017 image: prior pretrained-model exposure, not independent accuracy.'))
    for row in rows:
        row['image_sha256'] = sha(DATA / row['image'])
        label_path = Path(row['image'].replace('images/', 'labels/')).with_suffix('.txt')
        (DATA / label_path).parent.mkdir(parents=True, exist_ok=True)
        text = ''
        for b in row['boxes']:
            a, top, c, bottom = b['xyxy']
            normalized = [(a+c)/2/row['width'], (top+bottom)/2/row['height'], (c-a)/row['width'], (bottom-top)/row['height']]
            text += str(b['class_id']) + ' ' + ' '.join(f'{v:.10f}' for v in normalized) + '\n'
        (DATA / label_path).write_text(text)
        row.update(label=str(label_path), label_sha256=sha(DATA / label_path))
    groups = validate_manifest(rows)
    config = yaml.safe_load((Path(ultralytics.__file__).parent / 'cfg/datasets/coco128.yaml').read_text())
    (DATA / 'fit_only.yaml').write_text(yaml.safe_dump(dict(path=str(DATA), train='images/train', val='images/train', names=config['names'])))
    manifest = dict(schema_version=1, target='personal bag candidates, COCO IDs 24/26/28',
                    annotation_definition=annotations['definition'], phone_annotation_origin='ai_visual_review',
                    human_verified=False, independent_evaluation=False, event_labels='missing', rows=rows,
                    groups=groups, public_orphan_labels_excluded=orphan_labels,
                    public_images_without_label_excluded=sorted(p.name for stem, p in images.items() if stem not in {x.stem for x in (public/'labels/train2017').glob('*.txt')}),
                    excluded_public_negatives=annotations['excluded_public_negative_ids'],
                    trainer_validation='Fit-only alias of training images. Regression images are not accessed by the trainer.',
                    public_source='https://docs.ultralytics.com/datasets/detect/coco128/',
                    public_exposure='COCO train2017 was used by the pretrained model. Image-disjoint fine-tuning regression is not an independent benchmark.')
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Complete label overlay gallery, independent of detector output.
    for role in ('train', 'regression'):
        selected = [r for r in rows if r['role'] == role]
        for page in range((len(selected)+7)//8):
            sheet = Image.new('RGB', (1200, 1160), '#171a16')
            draw = ImageDraw.Draw(sheet)
            for slot, row in enumerate(selected[page*8:(page+1)*8]):
                image = Image.open(DATA / row['image'])
                overlay = ImageDraw.Draw(image)
                for b in row['boxes']:
                    overlay.rectangle(b['xyxy'], outline='#c8ff75', width=3)
                image.thumbnail((590, 250)); x, y = slot%2*600, slot//2*290
                sheet.paste(image, (x, y+28)); draw.text((x+5, y+5), row['id']+' | '+str(len(row['boxes']))+' bags', fill='white')
            sheet.save(OUT / f'labels-{role}-{page:02}.jpg', quality=95)
    counts = {role: dict(images=sum(r['role']==role for r in rows), bags=sum(len(r['boxes']) for r in rows if r['role']==role)) for role in ('train','regression')}
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
