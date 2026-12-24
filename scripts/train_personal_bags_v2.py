"""Fixed data-replay correction trial; preserve every prior result and deployment."""
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

import train_personal_bags_v1 as evaluation
from prepare_personal_bags_v1 import ROOT, sha, validate_manifest

DATA=ROOT/'data/retail/personal_bags_v2';OUT=ROOT/'outputs/personal_bags_v2';EXP=ROOT/'outputs/experiments/personal_bags_v2'
BASE=ROOT/'yolo11n.pt'


def extended_gate(baseline,candidate):
    checks=evaluation.fixed_gate(baseline,candidate)
    def panel(result,predicate):return evaluation.aggregate([r for r in result['rows'] if predicate(r)])
    panels={
        'original_public_regression':lambda r:r['role']=='regression' and r['id'].startswith('COCO_') and 'val2017' not in r['id'],
        'fresh_public_regression':lambda r:r['role']=='regression' and r['id'].startswith('COCO_val2017_'),
        'MERL_negative_regression':lambda r:r['id'].startswith('MERL_'),
        'Test_negative_regression':lambda r:r['id'].startswith('Test_'),
        'fresh_basket_negative_regression':lambda r:r['role']=='regression' and r['id'].startswith('BASKET_')
    }
    details={}
    for name,predicate in panels.items():
        b,c=panel(baseline,predicate),panel(candidate,predicate);details[name]=dict(baseline=b,candidate=c)
        checks[name+'_matches_do_not_decrease']=c['tp']>=b['tp']
        checks[name+'_false_boxes_do_not_increase']=c['fp']<=b['fp']
    checks['fresh_baskets_have_zero_false_bag_boxes']=details['fresh_basket_negative_regression']['candidate']['fp']==0
    def suitcase_matches(result):
        return sum(sum(r['targets'][m['target']]['class_id']==28 for m in r['matches']) for r in result['rows'] if r['role']=='regression')
    checks['suitcase_matches_do_not_decrease']=suitcase_matches(candidate)>=suitcase_matches(baseline)
    return checks,details


def main():
    if EXP.exists():raise ValueError('Refusing to overwrite V2 experiment')
    manifest=json.loads((DATA/'manifest.json').read_text());rows=manifest['rows'];validate_manifest(rows)
    review=json.loads((DATA/'review.json').read_text())
    if review['manifest_sha256']!=sha(DATA/'manifest.json') or review['human_verified'] is not False:raise ValueError('Annotation review differs')
    frozen=[DATA/'manifest.json',DATA/'fit_only.yaml',DATA/'review.json',Path(__file__),ROOT/'scripts/prepare_personal_bags_v2.py',ROOT/'scripts/prepare_personal_bags_v1.py',ROOT/'scripts/train_personal_bags_v1.py',ROOT/'outputs/experiments/personal_bags_v1/report.json']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in frozen}
    for row in rows:
        for key in ('image','label'):
            p=DATA/row[key];digest=sha(p)
            if digest!=row[key+'_sha256']:raise ValueError('Image/label fingerprint changed')
            hashes[str(p.relative_to(ROOT))]=digest
    EXP.mkdir(parents=True)
    plan=dict(client_date='2026-11-05',input_hashes=hashes,warm_start_sha256=sha(BASE),
              epochs=20,checkpoint='fixed last.pt at epoch 20',imgsz=640,batch=4,seed=42,freeze=10,optimizer='AdamW',lr0=.0002,
              confidence=.4,nms_iou=.7,match_iou=.5,reason='Correct V1 replay imbalance and add basket negatives. Preserve V1 as failed development trial; no independent claim.',
              gate='Every original and extended_gate criterion must pass. No checkpoint/threshold sweep.',
              trainer_validation='Training images only, including fit-only final validation; new regression never enters trainer.',
              no_automatic_promotion=True,independent_accuracy=False,event_accuracy=None,default_changed=False)
    (EXP/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    evaluation.DATA=DATA;evaluation.OUT=OUT;evaluation.EXP=EXP
    torch.set_num_threads(4);cv2.setNumThreads(2)
    baseline=evaluation.assess(YOLO(str(BASE)),rows,'baseline')
    print('BASELINE',json.dumps(baseline['summary']),flush=True)
    model=YOLO(str(BASE))
    def progress(trainer):(EXP/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=20))+'\n')
    model.add_callback('on_train_epoch_end',progress)
    model.train(data=str(DATA/'fit_only.yaml'),epochs=20,patience=0,imgsz=640,batch=4,workers=0,device='cpu',seed=42,deterministic=True,
                optimizer='AdamW',lr0=.0002,freeze=10,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,fliplr=.5,flipud=0.,
                cache=False,amp=False,plots=False,val=False,project=str(EXP),name='training')
    weight=EXP/'training/weights/last.pt';checkpoint=dict(path=str(weight.relative_to(ROOT)),sha256=sha(weight),selection='fixed_final_epoch_20')
    (EXP/'checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
    candidate=evaluation.assess(YOLO(str(weight)),rows,'candidate');checks,panels=extended_gate(baseline,candidate)
    for path,digest in hashes.items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen input changed')
    if sha(BASE)!=plan['warm_start_sha256']:raise ValueError('Baseline changed')
    report=dict(status='complete',checkpoint=checkpoint,baseline=baseline,candidate=candidate,gate_checks=checks,extra_panels=panels,
                passes_development_gate=all(checks.values()),default_changed=False,independent_accuracy=False,event_accuracy=None,
                operational_alerts_validated=False,phone_human_verified=False)
    (EXP/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('FINAL',json.dumps(checks),flush=True);print('CANDIDATE',json.dumps(candidate['summary']),flush=True)


if __name__=='__main__':main()
