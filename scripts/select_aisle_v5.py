"""Select on expanded validation only, then evaluate the frozen group-31 labels."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import torch
from ultralytics import YOLO

from products import ROOT, validate
from calibrate_aisle_products import measure


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    dataset = ROOT / 'data/retail/aisle_products_v5'
    validate(dataset)
    paths = [ROOT / 'outputs/calibration/aisle_v5_baseline/validation.json',
             ROOT / 'outputs/calibration/aisle_v5_trained/validation.json']
    reports = [json.loads(path.read_text()) for path in paths]
    for report in reports:
        assert report['selection_split'] == 'val'
        assert Path(report['dataset']) == dataset
        assert checksum(Path(report['model'])) == report['model_sha256']
    # Keep the current model on a tie. Do not inspect test scores for selection.
    plan = json.loads((ROOT/'outputs/aisle_v5_review/experiment_plan.json').read_text())
    assert reports[0]['model_sha256'] == plan['base_model_sha256']
    winner = int(reports[1]['selected']['f1'] > reports[0]['selected']['f1']
                 and reports[1]['selected']['recall'] >= reports[0]['selected']['recall'])
    report = reports[winner]
    selection = dict(model=report['model'],model_sha256=report['model_sha256'],
                     confidence=report['selected']['confidence'],
                     nms_iou=report['selected']['nms_iou'],imgsz=report['imgsz'],
                     selected_candidate=['previous','expanded_v5'][winner],
                     validation=report['selected'],
                     candidates=[dict(candidate=name,**r['selected']) for name,r in
                                 zip(['previous','expanded_v5'],reports)],
                     selection_rule=plan['selection_rule'],
                     dataset_manifest_sha256=checksum(dataset/'frames.json'),
                     limitations='Provisional AI labels; same camera setup; lower aisle ROI only')
    output = ROOT / 'outputs/models/aisle_products_v5_selected.pt'
    shutil.copyfile(report['model'], output)
    selection['exported_model'] = str(output)
    metadata = output.with_suffix('.json')
    metadata.write_text(json.dumps(selection,indent=2)+'\n')
    root = ROOT / 'outputs/aisle_v5_holdout'
    annotations = root / 'annotations.json'
    lock = json.loads((root/'annotation_lock.json').read_text())
    assert checksum(annotations) == lock['annotation_sha256']
    for filename, digest in lock['sample_sha256'].items():
        assert checksum(root/filename) == digest
    labels = json.loads(annotations.read_text())
    rows = json.loads((dataset/'frames.json').read_text())
    assert not set(plan['reserved_groups']) & {str(row['group']) for row in rows}
    assert labels['group'] == plan['fresh_evaluation_group']
    # Freeze the decision on disk before any held-out predictions.
    frozen = dict(selection,annotation_sha256=lock['annotation_sha256'])
    frozen_path = root/'frozen_selection.json'
    if frozen_path.exists():
        assert json.loads(frozen_path.read_text()) == frozen, 'Previously frozen selection differs'
    else:
        frozen_path.write_text(json.dumps(frozen,indent=2)+'\n')
    torch.set_num_threads(4)
    model = YOLO(str(output))
    assert model.names == {0:'product'}
    frames = []
    for row in labels['rows']:
        if row['excluded']:
            continue
        image = root/f"{row['index']:02}.jpg"
        result = model.predict(str(image),conf=selection['confidence'],
                               iou=selection['nms_iou'],imgsz=selection['imgsz'],
                               device='cpu',verbose=False)[0]
        frame = dict(index=row['index'],source_frame=row['frame'],
                     targets=row['boxes_xyxy'],boxes=result.boxes.xyxy.cpu().tolist(),
                     scores=result.boxes.conf.cpu().tolist())
        frame['metrics'] = measure([frame],selection['confidence'],1.0)
        frames.append(frame)
        overlay = cv2.imread(str(image))
        for color, boxes in [((0,220,0),frame['targets']),((255,0,255),frame['boxes'])]:
            for x1,y1,x2,y2 in boxes:
                cv2.rectangle(overlay,(round(x1),round(y1)),(round(x2),round(y2)),color,2)
        cv2.imwrite(str(root/f"evaluated_{row['index']:02}.jpg"),overlay)
    metrics = measure(frames,selection['confidence'],1.0)
    metrics['nms_iou'] = selection['nms_iou']
    negatives = [f for f in frames if not f['targets']]
    evaluated = dict(selection=frozen,group='31',images=len(frames),
                     boxes=sum(len(f['targets']) for f in frames),metrics=metrics,
                     negative_images=len(negatives),negative_images_with_fp=sum(bool(f['boxes']) for f in negatives),
                     exclusions=[r for r in labels['rows'] if r['excluded']],
                     label_status=labels['label_status'],frames=frames,
                     scope=labels['scope'],match_iou=.5)
    (root/'evaluation.json').write_text(json.dumps(evaluated,indent=2)+'\n')
    print(json.dumps(dict(selection=selection,holdout=metrics),indent=2))


if __name__ == '__main__':
    main()
