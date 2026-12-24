"""Verify first basket trial; render a separate combined demo only after fixed gate passes."""
import json,csv,cv2,shutil,re,math
from pathlib import Path
from ultralytics import YOLO
import torch
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import score,total_scores
from train_shopping_baskets_v1 import DATA,EXP,OUT,BASE

def verify():
 plan=json.loads((EXP/'plan.json').read_text());report=json.loads((EXP/'report.json').read_text());manifest=json.loads((DATA/'manifest.json').read_text());refs={r['index']:r for r in manifest['rows']}
 for p,digest in plan['input_hashes'].items():assert sha(ROOT/p)==digest
 assert sha(ROOT/'scripts/train_shopping_baskets_v1.py')==plan['runner_sha256'];assert sha(ROOT/'scripts/report_real_store_video_run.py')==plan['matching_sha256'];assert sha(BASE)==plan['warm_start_sha256'];assert sha(ROOT/report['checkpoint']['weight'])==report['checkpoint']['sha256'];assert YOLO(str(ROOT/report['checkpoint']['weight'])).names=={0:'shopping_basket'}
 with (EXP/'training/results.csv').open() as f:epochs=list(csv.DictReader(f))
 assert len(epochs)==40 and [int(float(next(v for k,v in r.items() if k.strip()=='epoch'))) for r in epochs]==list(range(1,41))
 assert 'val: images/train' in (EXP/'fit_only.yaml').read_text();groups={}
 for r in manifest['rows']:
  if r['group'] in groups:assert groups[r['group']]==r['split']
  groups[r['group']]=r['split']
 for split,result in report['results'].items():
  assert {r['index'] for r in result['rows']}=={r['index'] for r in manifest['rows'] if r['split']==split}
  for r in result['rows']:
   ref=refs[r['index']];im=cv2.imread(str(DATA/ref['image']));h,w=im.shape[:2];gt=[[a*w,b*h,c*w,d*h] for a,b,c,d in ref['boxes_xyxy_normalized']];assert r['targets']==gt;assert score(gt,r['predictions'])==r['counts'];assert r['negative_fp']==(r['counts']['fp'] if not gt else 0)
  summary=total_scores(result['rows'],'counts');summary.update(negative_images=sum(not r['targets'] for r in result['rows']),negative_fp=sum(r['negative_fp'] for r in result['rows']));assert summary==result['summary']
 assert report['passes_fixed_gate']==all(r['summary']['precision']>=.8 and r['summary']['recall']>=.7 and r['summary']['negative_fp']==0 for r in report['results'].values())
 tests=(EXP/'tests.log').read_text();assert 'Ran 151 tests' in tests and 'OK' in tests
 return report

def demo(report):
 if not report['passes_fixed_gate']:return dict(status='not_rendered_gate_failed',default_changed=False)
 # Preserved person/product overlays are used verbatim; new basket calls see original raw frames.
 source=ROOT/'data/raw/IMG_1467.MOV';previous=ROOT/'outputs/real_store_video_runs/run_10d0c16e/IMG_1467/annotated.mp4';metadata=json.loads((previous.parent/'summary.json').read_text());assert sha(source)==metadata['source_sha256'];model=YOLO(str(ROOT/report['checkpoint']['weight']));torch.set_num_threads(4);raw=cv2.VideoCapture(str(source));old=cv2.VideoCapture(str(previous));fps=metadata['fps'];w,h=metadata['width'],metadata['height'];p=OUT/'person_product_basket_demo.mp4';writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h));assert writer.isOpened();rows=[];frame=0
 while True:
  ok,im=raw.read();overlay_ok,pic=old.read();assert ok==overlay_ok
  if not ok:break
  pred=model.predict(im,conf=.25,iou=.45,imgsz=640,device='cpu',verbose=False)[0]
  for x,y,z,t,confidence,cls in pred.boxes.data.tolist():
   assert int(cls)==0;rows.append(dict(frame=frame,confidence=confidence,box=[x,y,z,t]));cv2.rectangle(pic,(round(x),round(y)),(round(z),round(t)),(230,70,230),2);cv2.putText(pic,f'basket candidate {confidence:.2f}',(round(x),max(85,round(y)-4)),0,.6,(230,70,230),2)
  cv2.rectangle(pic,(0,0),(w-1,53),(20,20,20),-1);cv2.putText(pic,'DEVELOPMENT | people + held-product + basket candidates',(12,22),0,.65,(255,255,255),1);cv2.putText(pic,'Blue person / green product / magenta basket | no ownership or action recognition',(12,45),0,.55,(0,220,255),1);writer.write(pic);frame+=1
 raw.release();old.release();writer.release();assert frame==metadata['frames_processed'];cap=cv2.VideoCapture(str(p));n=0
 while True:
  ok,im=cap.read()
  if not ok:break
  assert im.shape[:2]==(h,w);n+=1
 cap.release();assert n==frame;(OUT/'basket_predictions.json').write_text(json.dumps(rows,indent=2));result=dict(status='experimental_demo_complete',file=p.name,frames=frame,basket_predictions=len(rows),source_sha256=sha(source),preserved_person_product_video_sha256=sha(previous),output_sha256=sha(p),scope='Related phone development video, no exhaustive basket references or new detector accuracy. Existing person/product overlays preserved, new basket predictions from raw source. Not promoted to defaults. Silent nominal-FPS video.')
 (OUT/'demo_verification.json').write_text(json.dumps(result,indent=2));return result

def main():
 report=verify();render=demo(report);shutil.copyfile('/tmp/shopping_baskets_v1_training.log',EXP/'training.log');decision=dict(status='complete',passes_fixed_gate=report['passes_fixed_gate'],default_changed=False,basket_model_promoted=False,demo=render,human_verified=False,independent_store_accuracy=False)
 (EXP/'verification.json').write_text(json.dumps(dict(status='passed',epochs=40,training_images=46,validation_images=18,test_images=10,tests_passed=151,scores_replayed=True,original_inputs_preserved=True,demo=render),indent=2));(EXP/'decision.json').write_text(json.dumps(decision,indent=2))
 lines=['# First curated shopping-basket detector','','Trained a separately versioned single-class YOLO11n basket detector on46 curated training images with28basket boxes and23negative images. Source web images and provisional AI corrections are not independent store-camera evidence.','', '| Held-out split | Images | TP | FP | FN | Precision | Recall | Negative-frame FP |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for split,result in report['results'].items():
  v=result['summary'];lines.append(f'| {split} | {len(result["rows"])} | {v["tp"]} | {v["fp"]} | {v["fn"]} | {v["precision"]:.3f} | {v["recall"]:.3f} | {v["negative_fp"]} |')
 lines+=['',f'Fixed development gate passed: **{report["passes_fixed_gate"]}**. Each split required precision>=0.8,recall>=0.7,and zero false detections on complete negative images. No thresholds or checkpoint selection were adjusted after results. Defaults remain unchanged.','', '## Method and verification','','Warm start: local COCO-pretrained yolo11n.pt. Class0 is shopping_basket.40fixed epochs,input640,batch4,seed42,AdamW learning rate0.001,mosaic0.25 with final5epochs closed,modest rotations/translation/scale and horizontal flips. Final last.pt only. Trainer validation aliases training images and its metrics are fit-only;18validation and10test images were evaluated only after the final checkpoint hash was frozen. Matching is confidence-ordered one-to-one IoU>=0.5 at confidence0.25,NMSIoU0.45. This is the first basket-specific model, with no comparable basket baseline.','', 'The two held-out photo sets have11and7reference baskets respectively; some images contain multiple baskets. Validation includes7negative images, test4. Source annotation mistakes were curated by AI and near-duplicate/group corrections recorded previously. Unknown remaining related stock-photo sources and label errors limit the result. The splits are now consumed development evidence for this experiment, not fresh final evidence for future tuning.','', 'All151tests passed. Verification replayed source hashes,split groups,40completed epochs,checkpoint class,all28held-out-image scores,and the frozen gate. This verifies implementation and provenance, not human annotation correctness.','', '## Integration decision','',render['status'],render.get('scope','The gate failed, so no combined basket demo or production integration was performed.'),'', 'The basket model has no person/product/action/ownership output. If a separate experimental combined video is rendered, it preserves previous person/product overlays and adds basket predictions from raw source. It is not new store-camera basket accuracy or a product-placement recognizer.','', 'Artifacts: outputs/shopping_baskets_v1/index.html; outputs/experiments/shopping_baskets_v1/plan.json,report.json,checkpoint.json,verification.json,decision.json. The source curated dataset and all previous models remain preserved.']
 (ROOT/'docs/shopping-baskets-detector-v1.md').write_text('\n'.join(lines)+'\n');p=OUT/'index.html';extra='<h2>Verification and decision</h2><p>151 tests passed. Fixed gate passed: '+str(report['passes_fixed_gate'])+'. Existing defaults unchanged.</p><p><a href="../../docs/shopping-baskets-detector-v1.md">Method and results</a> · <a href="../experiments/shopping_baskets_v1/verification.json">Verification</a> · <a href="../experiments/shopping_baskets_v1/decision.json">Decision</a></p>'
 if render['status']=='experimental_demo_complete':extra+='<h2>Experimental combined video</h2><p>Person/product overlays preserved; new basket candidates shown in magenta. Unscored on this footage; development only.</p><video controls style="max-width:100%" src="'+render['file']+'"></video>'
 p.write_text(p.read_text()+extra)
 for link in re.findall(r'(?:href|src)="([^"]+)"',p.read_text()):assert (OUT/link).exists()
 (ROOT/'outputs/basket_annotation_audit_v1/evaluation_consumption_shopping_baskets_v1.json').write_text(json.dumps(dict(status='consumed',experiment=str(EXP.relative_to(ROOT)),splits=['val','test'],report_sha256=sha(EXP/'report.json'),scope='Original reservation remains historical; these held-out photo splits are now consumed development evidence.'),indent=2));print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
