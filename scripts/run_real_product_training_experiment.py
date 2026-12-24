"""Train a small held-product pilot and report training-set fit only."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import uuid

import cv2
import torch
import ultralytics
from ultralytics import YOLO
import yaml
from build_real_product_development_v2 import validate, DEST, ROOT


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=20)
    args=parser.parse_args()
    if args.epochs<1:parser.error('Epochs must be positive')
    stats=validate()
    experiment=ROOT/'outputs/experiments'/('real_held_products_'+uuid.uuid4().hex[:8])
    snapshot=experiment/'dataset';snapshot.mkdir(parents=True)
    for folder in ['images','labels']:
        shutil.copytree(DEST/folder,snapshot/folder)
    rows=json.loads((DEST/'frames.json').read_text())
    source_hashes={p.relative_to(DEST).as_posix():digest(p) for p in DEST.rglob('*') if p.is_file()}
    config=experiment/'training_diagnostic.yaml'
    config.write_text('# Both paths deliberately reference the same development samples.\n# This is training fit, NOT independent validation or test data.\n'+yaml.safe_dump(dict(path=str(snapshot),train='images/development',val='images/development',names={0:'held_product'}),sort_keys=False))
    plan=dict(dataset=str(DEST.relative_to(ROOT)),dataset_stats=stats,
        reviewer_kind='ai',human_verified=False,independent_evaluation=False,
        metric_scope='Training-set resubstitution only. YAML val is an alias of the training images, required by the trainer; it is NOT a holdout.',
        epochs=args.epochs,device='cpu',imgsz=480,batch=4,seed=42,
        initialization='yolo11n.pt',initial_weights_sha256=digest(ROOT/'yolo11n.pt'),
        checkpoint_policy='Use last.pt after the fixed epoch budget, not best.pt selected by overlapping validation metrics.',
        torch_version=torch.__version__,ultralytics_version=ultralytics.__version__,
        input_hashes=source_hashes,negative_crops=stats['negative_crops'],
        limitation='Small positive-heavy AI-labeled hand-area crops. No validation/test independence, full-frame crop selector, action recognition or production accuracy established.')
    (experiment/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(f'Experiment directory: {experiment}',flush=True)
    print('Starting fixed-budget CPU training. All printed validation metrics refer to training images.',flush=True)
    torch.set_num_threads(4)
    model=YOLO(str(ROOT/'yolo11n.pt'))
    model.train(data=str(config),epochs=args.epochs,patience=0,device='cpu',imgsz=480,batch=4,
        workers=0,seed=42,deterministic=True,optimizer='AdamW',lr0=.001,
        mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,
        fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,
        val=False,project=str(experiment),name='training',exist_ok=False)
    weights=Path(model.trainer.save_dir)/'weights/last.pt'
    trained=YOLO(str(weights))
    if trained.names!={0:'held_product'}:raise ValueError('Unexpected trained class schema')
    metrics=trained.val(data=str(config),split='train',device='cpu',imgsz=480,batch=4,
        workers=0,plots=False,project=str(experiment),name='training_fit_diagnostic')
    fit={k:float(v) for k,v in metrics.results_dict.items()}
    gallery=experiment/'gallery';gallery.mkdir();cards=[];predictions=[]
    for r in rows:
        p=snapshot/r['image'];raw=cv2.imread(str(p))
        result=trained.predict(raw,conf=.25,imgsz=480,device='cpu',verbose=False)[0]
        im=result.plot();name=Path(r['image']).name
        cv2.imwrite(str(gallery/name),im)
        for box in result.boxes.data.cpu().tolist():
            predictions.append(dict(image=r['image'],source=r['source'],frame=r['frame'],xyxy=box[:4],confidence=box[4],class_id=int(box[5])))
        cards.append(f'<article><h2>{html.escape(name)}</h2><p>{len(r["boxes"])} AI-labeled targets; {len(result.boxes)} predictions at confidence 0.25</p><img src="{html.escape(name)}" width="480" height="480"></article>')
    (gallery/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Held-product training fit</title><style>body{font:16px system-ui;background:#18212b;color:#eee;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:20px}article{background:#253240;padding:16px}img{max-width:100%;height:auto}</style><h1>Predictions on training images</h1><p>Development diagnostic only. These images were used for training. Boxes are model predictions; source labels are AI-reviewed. This does not measure accuracy on new shoppers or sessions.</p><main>'+''.join(cards)+'</main>')
    (experiment/'training_predictions.json').write_text(json.dumps(predictions,indent=2)+'\n')
    for path,expected in source_hashes.items():
        if digest(DEST/path)!=expected:raise ValueError('Original dataset changed during experiment')
    with (Path(model.trainer.save_dir)/'results.csv').open(newline='') as stream:
        history=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(stream)]
    loss={k:dict(first=float(history[0][k]),last=float(history[-1][k])) for k in ['train/box_loss','train/cls_loss','train/dfl_loss']}
    report=dict(status='complete',experiment=str(experiment.relative_to(ROOT)),weights=str(weights.relative_to(ROOT)),
        weights_sha256=digest(weights),class_names=trained.names,epochs_completed=len(history),
        training_fit_metrics=fit,training_loss=loss,independent_evaluation=False,
        human_verified=False,original_dataset_unchanged=True,training_images=len(rows),
        gallery=str((gallery/'index.html').relative_to(ROOT)),
        metric_scope=plan['metric_scope'],limitation=plan['limitation'])
    (experiment/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    losses='\n'.join(f'- {k}: {v["first"]:.4f} → {v["last"]:.4f}' for k,v in loss.items())
    (experiment/'report.md').write_text(f'# Held-product development training experiment\n\nCompleted {len(history)} epochs on {len(rows)} AI-reviewed hand-area crops using CPU and 480-pixel input. Final fixed-budget weights: `{weights.relative_to(ROOT)}`.\n\n## Training fit only\n\nEvery diagnostic image was also a training image. These scores are resubstitution against AI annotations, not independent validation/test results and not accuracy on new shoppers. Ultralytics requires a validation path; its alias here deliberately points to the training image directory. The final epoch checkpoint is used rather than selecting best.pt using overlapping metrics.\n\n```json\n{json.dumps(fit,indent=2)}\n```\n\n## Loss trend\n\n{losses}\n\nSee [training-image predictions](gallery/index.html). Confidence 0.25 is a fixed display threshold, not tuned on these images. Model boxes do not automatically certify source labels. Original dataset file hashes are unchanged.\n\nIndependent real sessions and a validated deployment crop policy are still needed before reliability claims. This detector recognizes held products in reviewed hand-area crops; it does not implement person/product ownership or placement recognition.\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
