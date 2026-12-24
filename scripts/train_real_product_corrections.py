"""Fixed-budget correction experiment with frozen development-only checks."""
import csv
import json
from pathlib import Path
import shutil
import time
import cv2
import torch
from ultralytics import YOLO
import yaml
from build_real_product_development_v2 import validate as validate_base
from build_real_product_corrections_v3 import DEST, ROOT, PANEL
from finalize_real_product_ai_review import sha
from products import check_box
from report_real_store_video_run import score,total_scores,overlap

OUT=ROOT/'outputs/experiments/real_held_products_corrections_v3'


def validate_data():
    validate_base()
    groups=[];seen=set();hashes=set()
    for name,expected in [('frames.json',76),('regression/frames.json',10)]:
        rows=json.loads((DEST/name).read_text())
        if len(rows)!=expected:raise ValueError('Unexpected reviewed sample count')
        for r in rows:
            key=(r['source'],r['frame'],tuple(r['crop_xyxy']))
            if key in seen:raise ValueError('Duplicate crop provenance')
            seen.add(key);groups.append(r['group'])
            if r['human_verified'] or not r['ai_reviewed']:raise ValueError('Invalid review status')
            im=DEST/r['image'];digest=sha(im)
            if digest!=r['image_sha256'] or digest in hashes:raise ValueError('Changed/duplicate sample')
            hashes.add(digest)
            if sha(ROOT/r['parent_image_project_path'])!=r['parent_image_sha256']:raise ValueError('Changed parent frame')
            decoded=cv2.imread(str(im))
            if decoded is None or decoded.shape[:2]!=(480,480):raise ValueError('Invalid image')
            label=DEST/('regression/labels' if name.startswith('regression') else 'labels/development')/(im.stem+'.txt')
            parsed=[]
            for line in label.read_text().splitlines():
                f=line.split()
                if len(f)!=5 or f[0]!='0':raise ValueError('Unexpected label class')
                b=list(map(float,f[1:]));check_box(b);parsed.append(b)
            if len(parsed)!=len(r['boxes']) or any(abs(a-b)>1e-9 for x,y in zip(parsed,r['boxes']) for a,b in zip(x,y)):raise ValueError('Label/review mismatch')
    if set(groups)!={'unconfirmed_recording_session'}:raise ValueError('Unconfirmed footage must stay grouped')
    train=json.loads((DEST/'frames.json').read_text());checks=json.loads((DEST/'regression/frames.json').read_text())
    if {(r['source'],r['frame']) for r in train}&{(r['source'],r['frame']) for r in checks}:raise ValueError('Exact regression frames entered training')


def assess(weights,rows,name):
    model=YOLO(str(weights));results=[];gallery=OUT/name;gallery.mkdir(exist_ok=False)
    for r in rows:
        path=ROOT/r['project_image'];im=cv2.imread(str(path))
        prediction=model.predict(im,conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)[0]
        pred=[(b[:4],b[4]) for b in prediction.boxes.data.cpu().tolist()]
        gt=[[(x-w/2)*480,(y-h/2)*480,(x+w/2)*480,(y+h/2)*480] for x,y,w,h in r['boxes']]
        counts=score(gt,pred)
        results.append(dict(key=r['key'],targets=len(gt),predictions=pred,counts=counts,negative=not gt))
        picture=prediction.plot()
        for a,b,c,d in gt:cv2.rectangle(picture,(round(a),round(b)),(round(c),round(d)),(0,220,255),1)
        cv2.imwrite(str(gallery/(r['key']+'.jpg')),picture)
    aggregate=total_scores(results,'counts');aggregate['negative_fp']=sum(r['counts']['fp'] for r in results if r['negative'])
    (OUT/(name+'.json')).write_text(json.dumps(dict(summary=aggregate,rows=results),indent=2)+'\n')
    return aggregate


def main():
    validate_data()
    if OUT.exists():raise ValueError('Refusing to overwrite fixed experiment')
    OUT.mkdir(parents=True);torch.set_num_threads(4)
    latest=json.loads((ROOT/'outputs/real_product_latest_experiment.json').read_text());baseline=ROOT/latest['weights']
    rows=json.loads((ROOT/'data/retail/real_held_products_development_v2/frames.json').read_text())
    original=[dict(**r,key='original_'+str(r['index']),project_image='data/retail/real_held_products_development_v2/'+r['image']) for r in rows]
    panel=[dict(**r,key='regression_'+str(r['index']),project_image=str(DEST.relative_to(ROOT))+'/'+r['image']) for r in json.loads((DEST/'regression/frames.json').read_text())]
    checks=original+panel
    input_paths=[p for p in DEST.rglob('*') if p.is_file()]
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in input_paths}
    plan=dict(baseline=str(baseline.relative_to(ROOT)),baseline_sha256=sha(baseline),dataset=str(DEST.relative_to(ROOT)),
        input_hashes=frozen,epochs=20,lr0=.0005,seed=42,imgsz=480,confidence=.25,nms_iou=.5,match_iou=.5,
        fixed_checkpoint='last.pt after 20 epochs; no selection on regression checks',
        criteria='Original-50 TP must not decrease and FP must not increase; regression-panel TP must not decrease and negative FP must not increase. At least one count must improve. Otherwise retain baseline as reference.',
        inference_change=dict(person_imgsz=960,crop_memory_frames=15),
        scope='Development only: original 50 are training examples, regression panel uses related recordings and nearby frames. Not independent validation/test. No threshold sweep.',
        human_verified=False)
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    baseline_original=assess(baseline,original,'baseline_original');baseline_panel=assess(baseline,panel,'baseline_regression')
    print('Frozen baseline checks:',baseline_original,baseline_panel,flush=True)
    snapshot=OUT/'dataset';shutil.copytree(DEST/'images',snapshot/'images');shutil.copytree(DEST/'labels',snapshot/'labels')
    config=OUT/'training_fit_only.yaml';config.write_text('# Training resubstitution alias only; regression panel is not used by trainer.\n'+yaml.safe_dump(dict(path=str(snapshot),train='images/development',val='images/development',names={0:'held_product'}),sort_keys=False))
    model=YOLO(str(baseline));started=time.perf_counter()
    model.train(data=str(config),epochs=20,patience=0,device='cpu',imgsz=480,batch=4,workers=0,seed=42,
        deterministic=True,optimizer='AdamW',lr0=.0005,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,
        scale=.15,fliplr=.5,flipud=0.,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training',exist_ok=False)
    candidate=Path(model.trainer.save_dir)/'weights/last.pt'
    candidate_original=assess(candidate,original,'candidate_original');candidate_panel=assess(candidate,panel,'candidate_regression')
    no_regression=(candidate_original['tp']>=baseline_original['tp'] and candidate_original['fp']<=baseline_original['fp'] and
        candidate_panel['tp']>=baseline_panel['tp'] and candidate_panel['negative_fp']<=baseline_panel['negative_fp'])
    improved=(candidate_original['tp']>baseline_original['tp'] or candidate_original['fp']<baseline_original['fp'] or
        candidate_panel['tp']>baseline_panel['tp'] or candidate_panel['negative_fp']<baseline_panel['negative_fp'])
    for name,digest in frozen.items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen data changed')
    result=dict(status='complete',candidate=str(candidate.relative_to(ROOT)),candidate_sha256=sha(candidate),baseline=str(baseline.relative_to(ROOT)),
        epochs_completed=20,training_seconds=round(time.perf_counter()-started,2),
        comparison=dict(original50=dict(baseline=baseline_original,candidate=candidate_original),regression10=dict(baseline=baseline_panel,candidate=candidate_panel)),
        passes_development_criteria=no_regression and improved,independent_evaluation=False,human_verified=False,
        original_model_preserved=True,scope=plan['scope'])
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    images=[]
    for r in checks:
        key=r['key'];old='baseline_original' if key.startswith('original_') else 'baseline_regression';new='candidate_original' if key.startswith('original_') else 'candidate_regression'
        images.append(f'<article><h2>{key}</h2><p>Baseline / candidate. Yellow outlines: AI labels.</p><img src="{old}/{key}.jpg" width="480"><img src="{new}/{key}.jpg" width="480"></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Correction experiment comparison</title><style>body{font:16px system-ui;background:#18212b;color:#eee;margin:24px}img{max-width:48%;height:auto}article{margin:25px 0}</style><h1>Development-only model comparison</h1><p>Same confidence 0.25, NMS IoU 0.5, input size 480. Original images were used for training; regression images are related footage, not independent test data.</p>'+''.join(images))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
