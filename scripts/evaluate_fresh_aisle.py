"""Evaluate the frozen aisle model on independently sampled group 16 frames."""
import hashlib
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from products import ROOT
from calibrate_aisle_products import measure


def main():
    root = ROOT / 'outputs/fresh_holdout_review'
    settings = json.loads((root / 'frozen_settings.json').read_text())
    annotation_path = root / 'annotations.json'
    assert hashlib.sha256(annotation_path.read_bytes()).hexdigest() == settings['annotation_sha256']
    model_path = Path(settings['model'])
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == settings['model_sha256']
    labels = json.loads(annotation_path.read_text())
    for filename, checksum in settings['sample_image_sha256'].items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == checksum
    training = json.loads((Path(settings['dataset']) / 'frames.json').read_text())
    assert labels['group'] not in {str(row['group']) for row in training}
    torch.set_num_threads(4)
    model = YOLO(str(model_path))
    assert model.names == {0: 'product'}
    frames = []
    for row in labels['rows']:
        if row['excluded']:
            continue
        path = root / f"{row['index']:02}.jpg"
        result = model.predict(str(path), conf=settings['confidence'],
                               iou=settings['nms_iou'], imgsz=settings['imgsz'],
                               device='cpu', verbose=False)[0]
        frame = dict(index=row['index'], source_frame=row['frame'],
                     targets=row['boxes'], boxes=result.boxes.xyxy.cpu().tolist(),
                     scores=result.boxes.conf.cpu().tolist())
        frames.append(frame)
        overlay = cv2.imread(str(path))
        for color, boxes in [((0, 200, 0), frame['targets']),
                             ((255, 0, 255), frame['boxes'])]:
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(overlay, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
        cv2.imwrite(str(root / f"evaluated_{row['index']:02}.jpg"), overlay)
    metrics = measure(frames, settings['confidence'], 1.0)
    # Inference already applied NMS; the matcher performs no second suppression.
    metrics['nms_iou'] = settings['nms_iou']
    report = dict(settings=settings, scope=labels['scope'], images=len(frames),
                  annotation_quality=labels['labels_status'], excluded_images=1,
                  match_iou=0.5, metrics=metrics, frames=frames,
                  limitation='One video group and provisional AI labels; no tuning on this evaluation.')
    (root / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
