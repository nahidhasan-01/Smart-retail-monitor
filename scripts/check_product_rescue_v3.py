"""Check global current+rescue fusion on preserved consumed object references."""
import json
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import cv2
import torch
from ultralytics import YOLO

import train_hand_handle_correction_v1 as historical
from product_rescue_v3 import infer_one,fuse,RESCUE_MIN_CONFIDENCE,DUPLICATE_IOU
from report_real_store_video_run import score,total_scores
from run_real_store_videos import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/bag_placement_candidate_v3/rescue_object_regression'


def main():
    if (OUT/'report.json').exists():raise ValueError('Preserve the completed rescue regression')
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text())
    paths={'current':ROOT/config['weights']['held_product']['path'],'rescue':ROOT/'outputs/experiments/bag_entry_products_v3/training/weights/last.pt'}
    frozen={name:dict(path=str(path.relative_to(ROOT)),sha256=sha(path)) for name,path in paths.items()}
    inputs=[Path(__file__),ROOT/'scripts/product_rescue_v3.py',ROOT/'scripts/product_nested_duplicates_v1.py',historical.OUT/'test_references.json',historical.OUT/'phone_references.json']
    plan=dict(models=frozen,input_hashes={str(path.relative_to(ROOT)):sha(path) for path in inputs},rescue_min_confidence=RESCUE_MIN_CONFIDENCE,
              duplicate_iou=DUPLICATE_IOU,primary_confidence=.25,model_nms_iou=.5,match_iou=.5,primary_boxes_preserved=True,
              independence=False,gate='All seven consumed panels retain matches and add no false boxes. One fixed rescue policy; no threshold sweep.')
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    primary_model=YOLO(str(paths['current']));rescue_model=YOLO(str(paths['rescue']))
    refs,phone,raw,windows,recorded=historical.context();details=[]
    def compare(image,bounds,targets,metadata,crop=None):
        primary=infer_one(primary_model,image,bounds);extra=infer_one(rescue_model,image,bounds)
        predictions={'current':primary,'rescue':fuse(primary,extra)}
        scores={}
        for name,boxes in predictions.items():
            values=[]
            for row in boxes:
                box=row['box']
                if crop:
                    a,b,c,d=crop
                    if not (a<=(box[0]+box[2])/2<c and b<=(box[1]+box[3])/2<d):continue
                    box=[max(0.,box[0]-a),max(0.,box[1]-b),min(480.,box[2]-a),min(480.,box[3]-b)]
                values.append((box,row['confidence']))
            scores[name]=score(targets,values)
        details.append(dict(metadata,targets=targets,predictions=predictions,counts=scores))
    for reference in refs:
        if reference['status']!='accepted':continue
        key=(historical.project(historical.TEST_SOURCE),reference['frame'])
        compare(raw[key],windows[key],reference['boxes'],dict(panel='Test_'+reference['panel'],frame=reference['frame'],negative=not reference['boxes']))
    for row in phone['revised']:
        key=(row['source'],row['frame']);targets=historical.labels_to_pixels(row['boxes'])
        compare(raw[key],windows[key],targets,dict(panel='revised',source=row['source'],frame=row['frame'],negative=not targets),crop=row['crop_xyxy'])
    for panel in ['runtime','regression']:
        for row in phone[panel]:
            image=cv2.imread(str(ROOT/row['project_image']));assert image is not None
            height,width=image.shape[:2]
            compare(image,[(0,0,width,height)],row['pixel_boxes'],dict(panel=panel,index=row['index'],image=row['project_image'],negative=not row['pixel_boxes']))
    def selected(panel):
        if panel=='Test_combined':return [row for row in details if row['panel'].startswith('Test_')]
        if panel=='Test_negatives':return [row for row in details if row['panel'].startswith('Test_') and row['negative']]
        return [row for row in details if row['panel']==panel]
    panels={}
    for panel in ['Test_original10','Test_additional4','Test_combined','Test_negatives','revised','runtime','regression']:
        panels[panel]={name:total_scores([dict(counts=row['counts'][name]) for row in selected(panel)],'counts') for name in ['current','rescue']}
    checks={panel:rows['rescue']['tp']>=rows['current']['tp'] and rows['rescue']['fp']<=rows['current']['fp'] for panel,rows in panels.items()}
    for path,digest in plan['input_hashes'].items():assert sha(ROOT/path)==digest
    for name,path in paths.items():assert sha(path)==frozen[name]['sha256']
    result=dict(panels=panels,checks=checks,all_object_checks_passed=all(checks.values()),details=details,
                development_only=True,human_verified=False,independent_accuracy=False,deployed=False)
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['panels','checks','all_object_checks_passed']},indent=2),flush=True)


if __name__=='__main__':main()
