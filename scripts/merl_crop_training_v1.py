"""Versioned crop-training experiment; no defaults changed."""
import json,sys,cv2,torch
from pathlib import Path
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_tiled_inference import tile_windows,predict_detail,SETTINGS
from report_real_store_video_run import score,total_scores
DATA=ROOT/'data/retail/merl_crop_training_v1'
OUT=ROOT/'outputs/experiments/merl_crop_training_v1'
BASE=ROOT/'outputs/experiments/merl_fullframe_v2/training/weights/last.pt'

def crop_labels(row,window):
 """Reject a whole crop if any target crosses its boundary; never erase fragments."""
 x,y,z,t=window;labels=[]
 for cls,key in enumerate(('hands','products')):
  for a,b,c,d in row[key]:
   if min(c,z)<=max(a,x) or min(d,t)<=max(b,y):continue
   if not (x<=a<c<=z and y<=b<d<=t):return None
   labels.append((cls,[a-x,b-y,c-x,d-y]))
 return labels

def build():
 if DATA.exists() or OUT.exists():raise ValueError('Refuse overwrite')
 OUT.mkdir(parents=True);(DATA/'images/train').mkdir(parents=True);(DATA/'labels/train').mkdir(parents=True)
 manifest=json.loads((ROOT/'data/retail/merl_fullframe_v2/frames.json').read_text());records=[]
 for row in manifest['train']:
  assert row['joint_complete'] and sha(ROOT/row['image_path'])==row['image_sha256']
  im=cv2.imread(str(ROOT/row['image_path']));h,w=im.shape[:2]
  for i,window in enumerate([(0,0,w,h),*tile_windows(w,h)]):
   labels=crop_labels(row,window)
   if labels is None:continue
   x,y,z,t=window;name=f'{row["subject"]}_{row["frame"]:06}_{i}';path=DATA/'images/train'/f'{name}.jpg';cv2.imwrite(str(path),im[y:t,x:z]);lines=[]
   for cls,(a,b,c,d) in labels:lines.append(f'{cls} {(a+c)/2/(z-x):.9f} {(b+d)/2/(t-y):.9f} {(c-a)/(z-x):.9f} {(d-b)/(t-y):.9f}')
   label=DATA/'labels/train'/f'{name}.txt';label.write_text('\n'.join(lines)+'\n' if lines else '')
   records.append(dict(subject=row['subject'],source=row['source'],source_sha256=row['source_sha256'],frame=row['frame'],parent=row['image_path'],parent_sha256=row['image_sha256'],window=window,labels=labels,image=str(path.relative_to(ROOT)),image_sha256=sha(path),label=str(label.relative_to(ROOT)),label_sha256=sha(label),negative=not labels,annotation_note=row['note']))
 (DATA/'manifest.json').write_text(json.dumps(dict(rows=records,scope='Only previously joint-complete AI-reviewed training frames. All intersecting targets must be fully contained; entire crop rejected otherwise. Empty hands, clothing and stationary shelf stock remain negatives under handled-product semantics. No synthetic labels or new review claims.'),indent=2))
 (DATA/'fit_only.yaml').write_text(f'path: {DATA}\ntrain: images/train\nval: images/train\nnames:\n  0: visible_hand\n  1: handled_product\n')
 plan=dict(baseline=str(BASE.relative_to(ROOT)),baseline_sha256=sha(BASE),manifest_sha256=sha(DATA/'manifest.json'),runner_sha256=sha(Path(__file__)),settings=SETTINGS,training=dict(epochs=30,imgsz=960,batch=4,seed=42,optimizer='AdamW',lr0=.0003),evaluation='Fresh subjects2,6,9; frames100 and fractions.25,.5,.75. Annotate raw images before inference. Compare identical full+tiles inference on old and crop-trained weights; also retain original full pass. Strict IoU0.5, conf0.25. Gate: product TP strictly improves, product FP does not increase, hand TP does not decrease, hand FP does not increase; no default promotion.',reserved_subjects_untouched=list(range(35,42)),default_changed=False)
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2));print('Training images',len(records),'negative',sum(r['negative'] for r in records),flush=True)

def train():
 torch.set_num_threads(4);model=YOLO(str(BASE))
 model.train(data=str(DATA/'fit_only.yaml'),epochs=30,patience=0,imgsz=960,batch=4,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',lr0=.0003,mosaic=0,close_mosaic=0,degrees=10,translate=.05,scale=.1,fliplr=.5,flipud=.5,cache=False,amp=False,plots=False,val=False,project=str(OUT),name='training')
 print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='build':build()
 elif sys.argv[1]=='train':train()
