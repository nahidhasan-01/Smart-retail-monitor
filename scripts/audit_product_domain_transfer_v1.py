"""Reproduce installed-library class-name transfer without modifying training/checkpoints."""
import json,torch
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from run_real_store_videos import ROOT,sha
from train_product_domains_v1 import EXP,BASELINES

def main():
 torch.set_num_threads(2);source=YOLO(str(BASELINES['merl'])).model;target=DetectionModel(source.yaml,nc=1,verbose=False);target.names={0:'handled_product'};target.load(source,verbose=False);src=source.state_dict();dst=target.state_dict();keys=[]
 for i,seq in enumerate(target.model[-1].cv3):
  for suffix in ('weight','bias'):
   key=f'model.{len(target.model)-1}.cv3.{i}.{len(seq)-1}.{suffix}';assert dst[key].shape[0]==1 and src[key].shape[0]==2;assert torch.equal(dst[key][0],src[key][1]);keys.append(key)
 assert len(keys)==6
 import ultralytics.nn.tasks as tasks
 from ultralytics.models.yolo.detect import train
 audit=dict(status='verified',original_plan_expectation='The descriptive plan expected incompatible final class output rows to be reinitialized.',observed_behavior='Installed Ultralytics remaps final classification rows by matching class names before ordinary shape-based loading. MERL source class1 handled_product maps to target class0 handled_product; source class0 visible_hand is not copied into the product output. This clarification preserves the original frozen plan and training run. No threshold/label/setting changes.',classification_tensors_verified=keys,source_names=source.names,target_names=target.names,baseline_sha256=sha(BASELINES['merl']),library_source_hashes={tasks.__file__:sha(Path(tasks.__file__)),train.__file__:sha(Path(train.__file__))},runner_sha256=sha(Path(__file__)))
 (EXP/'class_transfer_audit.json').write_text(json.dumps(audit,indent=2));print('Verified product row1 -> row0 for all six classification output tensors',flush=True)
if __name__=='__main__':main()
