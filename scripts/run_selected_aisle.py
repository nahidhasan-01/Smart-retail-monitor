"""Apply the validation-selected model/settings consistently to evaluation and video."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from products import ROOT


def select():
    files=[ROOT/'outputs/calibration/aisle_products/validation.json',ROOT/'outputs/calibration/aisle_products_v2/validation.json']
    reports=[json.loads(p.read_text()) for p in files]
    if any(r['selection_split']!='val' for r in reports):raise ValueError('Selection requires validation-only calibration')
    winner=0 if reports[0]['selected']['f1']>=reports[1]['selected']['f1'] else 1
    report=reports[winner]
    if hashlib.sha256(Path(report['model']).read_bytes()).hexdigest()!=report['model_sha256']:raise ValueError('Weights changed after calibration')
    result=dict(model=report['model'],model_sha256=report['model_sha256'],dataset=str(ROOT/'data/retail/aisle_products_v2'),imgsz=report['imgsz'],confidence=report['selected']['confidence'],nms_iou=report['selected']['nms_iou'],selected_candidate='original' if winner==0 else 'refined_v2',selection_rule='Maximum calibrated validation F1; a tie retains the original model',validation_candidates=[dict(candidate='original' if i==0 else 'refined_v2',calibration=str(files[i]),**r['selected']) for i,r in enumerate(reports)],label_status='Provisional AI annotations; independent human audit pending')
    output=ROOT/'outputs/calibration/selected_aisle.json';output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--select-only',action='store_true')
    args=p.parse_args();r=select()
    if args.select_only:return
    subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_aisle_products.py'),'--model',r['model'],'--dataset',r['dataset'],'--imgsz',str(r['imgsz']),'--conf',str(r['confidence']),'--nms-iou',str(r['nms_iou']),'--name','aisle_v2_selected_test'],check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/run_aisle_video.py'),str(ROOT/'data/MERL_Shopping_Dataset/videos/13_1_crop.mp4'),'--model',r['model'],'--imgsz',str(r['imgsz']),'--product-conf',str(r['confidence']),'--product-iou',str(r['nms_iou']),'--output',str(ROOT/'outputs/aisle_refined_runs')],check=True)

if __name__=='__main__':main()
