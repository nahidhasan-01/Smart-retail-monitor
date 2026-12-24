"""Replay consumed object checks; candidate fit is not independent accuracy."""
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

import train_hand_handle_correction_v1 as historical
from product_nested_duplicates_v1 import suppress_nested_duplicates
from run_real_product_runtime_v4 import evaluate,runtime_original
from run_real_store_videos import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/bag_placement_candidate_v3/object_regression'


class FilteredModel:
    def __init__(self,path):self.model=YOLO(str(path))
    def predict(self,*args,**kwargs):
        results=self.model.predict(*args,**kwargs)
        for result in results:
            filtered=suppress_nested_duplicates(result.boxes.data.cpu().numpy()).copy()
            result.boxes=Boxes(torch.as_tensor(filtered,dtype=result.boxes.data.dtype),result.orig_shape)
        return results


def main():
    if (OUT/'report.json').exists():raise ValueError('Preserve completed object regression')
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    refs,phone,raw,windows,recorded=historical.context()
    config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text());current=ROOT/config['weights']['held_product']['path']
    candidate=ROOT/'outputs/experiments/bag_entry_products_v3/training/weights/last.pt'
    models={'current':current,'candidate':candidate};frozen={name:dict(path=str(path.relative_to(ROOT)),sha256=sha(path)) for name,path in models.items()}
    (OUT/'plan.json').write_text(json.dumps(dict(models=frozen,confidence=.25,nms_iou=.5,match_iou=.5,filter='unchanged nested-product fragment filter',
         check='Every panel must retain matches without adding false boxes; no threshold/checkpoint sweep.',human_verified=False,independent_accuracy=False),indent=2)+'\n')
    reports={}
    for name,path in models.items():
        folder=OUT/name;folder.mkdir(exist_ok=True);model=FilteredModel(path)
        test=historical.infer_test(model,refs,raw,windows,recorded,folder,name)
        panels={f'Test_{key}':value['summary'] for key,value in test['panels'].items()}
        for panel in ['revised','runtime','regression']:
            result=runtime_original(model,phone[panel],raw,windows) if panel=='revised' else evaluate(model,phone[panel],folder/panel)
            panels[panel]=result['summary'];(folder/(panel+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        reports[name]=panels;print(name,json.dumps(panels),flush=True)
    checks={panel:reports['candidate'][panel]['tp']>=reports['current'][panel]['tp'] and reports['candidate'][panel]['fp']<=reports['current'][panel]['fp'] for panel in reports['current']}
    for name,path in models.items():assert sha(path)==frozen[name]['sha256']
    result=dict(models=frozen,panels=reports,gate_checks=checks,all_object_checks_passed=all(checks.values()),
                human_verified=False,independent_accuracy=False,default_changed=False,scope='Consumed AI-reviewed related development checks only.')
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
