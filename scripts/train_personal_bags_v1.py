"""One fixed bag-only fine-tuning trial; no checkpoint sweep or default promotion."""
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from prepare_personal_bags_v1 import DATA, OUT, ROOT, BAG_IDS, sha, validate_manifest
from report_real_store_video_run import overlap

EXP = ROOT / 'outputs/experiments/personal_bags_v1'
BASE = ROOT / 'yolo11n.pt'


def match_boxes(targets, predictions, threshold=.5):
    used, matches = set(), []
    for index in sorted(range(len(predictions)), key=lambda i: predictions[i]['confidence'], reverse=True):
        available = [(overlap(predictions[index]['box'], t['xyxy']), j) for j, t in enumerate(targets) if j not in used]
        if available:
            value, target = max(available)
            if value >= threshold:
                used.add(target)
                matches.append(dict(prediction=index, target=target, iou=value))
    return dict(tp=len(matches), fp=len(predictions)-len(matches), fn=len(targets)-len(matches)), matches


def aggregate(rows):
    counts = {k: sum(r['counts'][k] for r in rows) for k in ('tp', 'fp', 'fn')}
    counts.update(images=len(rows), precision=counts['tp']/(counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else None,
                  recall=counts['tp']/(counts['tp']+counts['fn']) if counts['tp']+counts['fn'] else None)
    return counts


def assess(model, rows, name):
    folder = OUT / name
    folder.mkdir(exist_ok=False)
    scored = []
    for row in rows:
        image = cv2.imread(str(DATA / row['image']))
        prediction = model.predict(image, classes=sorted(BAG_IDS), conf=.4, iou=.7, imgsz=640, device='cpu', verbose=False)[0]
        proposals = [dict(box=b.xyxy[0].tolist(), confidence=float(b.conf.item()), class_id=int(b.cls.item())) for b in prediction.boxes]
        counts, matches = match_boxes(row['boxes'], proposals)
        scored.append(dict(id=row['id'], role=row['role'], group=row['group'], targets=row['boxes'], predictions=proposals, counts=counts, matches=matches))
        for box in row['boxes']:
            a, b, c, d = map(round, box['xyxy']); cv2.rectangle(image, (a,b), (c,d), (100,255,200), 2)
        for box in proposals:
            a, b, c, d = map(round, box['box']); cv2.rectangle(image, (a,b), (c,d), (255,170,60), 2)
            cv2.putText(image, f"bag {box['confidence']:.0%}", (a,max(15,b-5)), 0, .45, (255,170,60), 1, cv2.LINE_AA)
        cv2.imwrite(str(folder / (row['id']+'.jpg')), image)
    subsets = {
        'phone_training_fit': [r for r in scored if r['id'].startswith('IMG_')],
        'public_training_fit': [r for r in scored if r['role']=='train' and r['id'].startswith('COCO_')],
        'public_regression': [r for r in scored if r['role']=='regression' and r['id'].startswith('COCO_')],
        'public_negative_regression': [r for r in scored if r['role']=='regression' and r['id'].startswith('COCO_') and not r['targets']],
        'video_negative_regression': [r for r in scored if r['role']=='regression' and not r['id'].startswith('COCO_')]
    }
    result = dict(rows=scored, summary={k:aggregate(v) for k,v in subsets.items()})
    result['recovered_table_targets'] = sum(sum(r['targets'][m['target']].get('instance')=='table_bag' for m in r['matches']) for r in scored if r['id'].startswith(('IMG_1470','IMG_1471')))
    result['matched_backpacks'] = sum(sum(r['targets'][m['target']].get('instance')=='worn_backpack' for m in r['matches']) for r in scored)
    (EXP / (name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def fixed_gate(baseline, candidate):
    b, c = baseline['summary'], candidate['summary']
    return {
        'missed_table_targets_at_least_14_of_16': candidate['recovered_table_targets']>=14,
        'missed_table_targets_strictly_improve': candidate['recovered_table_targets']>baseline['recovered_table_targets'],
        'worn_backpack_matches_do_not_decrease': candidate['matched_backpacks']>=baseline['matched_backpacks'],
        'phone_false_boxes_do_not_increase': c['phone_training_fit']['fp']<=b['phone_training_fit']['fp'],
        'public_regression_matches_do_not_decrease': c['public_regression']['tp']>=b['public_regression']['tp'],
        'public_regression_false_boxes_do_not_increase': c['public_regression']['fp']<=b['public_regression']['fp'],
        'public_negative_regression_has_zero_false_boxes': c['public_negative_regression']['fp']==0,
        'video_negative_false_boxes_do_not_increase': c['video_negative_regression']['fp']<=b['video_negative_regression']['fp']
    }


def main():
    if EXP.exists():
        raise ValueError('Refusing to overwrite experiment')
    manifest=json.loads((DATA/'manifest.json').read_text());rows=manifest['rows'];validate_manifest(rows)
    for row in rows:
        if sha(DATA/row['image'])!=row['image_sha256'] or sha(DATA/row['label'])!=row['label_sha256']:
            raise ValueError('Annotation image or label fingerprint differs')
    review=json.loads((DATA/'review.json').read_text())
    if review['human_verified'] is not False or review['reviewed_images']!=len(rows):
        raise ValueError('Missing AI annotation review provenance')
    EXP.mkdir(parents=True)
    frozen = [DATA/'manifest.json',DATA/'fit_only.yaml',DATA/'review.json',ROOT/'scripts/annotations/personal_bags_v1.json',Path(__file__),ROOT/'scripts/prepare_personal_bags_v1.py']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in frozen}
    for row in rows:
        for field in ('image','label'):
            path=DATA/row[field];hashes[str(path.relative_to(ROOT))]=sha(path)
    plan=dict(schema_version=1,client_date='2026-11-05',input_hashes=hashes,warm_start_sha256=sha(BASE),
              epochs=20,checkpoint='last.pt at fixed epoch 20',imgsz=640,batch=4,seed=42,optimizer='AdamW',lr0=.0002,freeze=10,
              confidence=.4,nms_iou=.7,match_iou=.5,
              gate='All checks in fixed_gate() must pass; freeze before baseline/candidate evaluation. No threshold/checkpoint sweep.',
              target='Dedicated bag branch using COCO IDs 24/26/28; 80-class head retained to preserve pretrained bag outputs. Other outputs are not used and must not replace the person/product models.',
              phone_split='All five related phone videos are training/development only; sampled phone scores measure training fit.',
              public_split='Image-disjoint fine-tuning regression; COCO train2017 prior exposure means it is not independent accuracy.',
              validation='Trainer uses only training images, including final fit-only validation; regression images accessed after final checkpoint.',
              promotion='No automatic promotion. An independent fully reviewed store session is still absent.',independent_accuracy=False,
              insertion_events_validated=False,default_changed=False)
    (EXP/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    torch.set_num_threads(4);cv2.setNumThreads(2)
    baseline=assess(YOLO(str(BASE)),rows,'baseline')
    print('BASELINE',json.dumps(baseline['summary']),flush=True)
    model=YOLO(str(BASE))
    def progress(trainer):
        (EXP/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=20))+'\n')
    model.add_callback('on_train_epoch_end',progress)
    model.train(data=str(DATA/'fit_only.yaml'),epochs=20,patience=0,imgsz=640,batch=4,workers=0,device='cpu',
                seed=42,deterministic=True,optimizer='AdamW',lr0=.0002,freeze=10,mosaic=.25,close_mosaic=5,
                degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,val=False,
                project=str(EXP),name='training')
    weight=EXP/'training/weights/last.pt'
    checkpoint=dict(path=str(weight.relative_to(ROOT)),sha256=sha(weight),selection='fixed_final_epoch_20')
    (EXP/'checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
    candidate=assess(YOLO(str(weight)),rows,'candidate');checks=fixed_gate(baseline,candidate)
    for path,digest in hashes.items():
        if sha(ROOT/path)!=digest:raise ValueError('A frozen input changed during training')
    if sha(BASE)!=plan['warm_start_sha256']:raise ValueError('Baseline checkpoint changed')
    report=dict(status='complete',checkpoint=checkpoint,baseline=baseline,candidate=candidate,gate_checks=checks,
                passes_development_gate=all(checks.values()),default_changed=False,independent_accuracy=False,
                event_accuracy=None,operational_alerts_validated=False,phone_human_verified=False)
    (EXP/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FINAL',json.dumps({k:report[k] for k in ('passes_development_gate','gate_checks','default_changed')}),flush=True)
    print('CANDIDATE',json.dumps(candidate['summary']),flush=True)


if __name__=='__main__':
    main()
