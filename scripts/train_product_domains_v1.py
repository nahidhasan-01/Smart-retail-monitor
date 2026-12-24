"""Fixed, separate camera-domain trials with product-only heads and final checkpoints."""
import json,sys,cv2,torch,shutil
from pathlib import Path
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha
from merl_crop_training_v1 import crop_labels
from merl_tiled_inference import tile_windows
EXP=ROOT/'outputs/experiments/product_domains_v1';DATA=ROOT/'data/retail/product_domains_v1';SOURCE=ROOT/'data/retail/detector_data_expansion_v1'
BASELINES=dict(merl=ROOT/'outputs/experiments/merl_crop_training_v1/training/weights/last.pt',phone=ROOT/'outputs/experiments/real_product_runtime_v4/training/weights/last.pt')

def prepare():
 if EXP.exists() or DATA.exists():raise ValueError('Refuse overwrite')
 reservation=json.loads((ROOT/'outputs/detector_data_expansion_v1/reservation.json').read_text())
 for p,digest in reservation['input_hashes'].items():assert sha(ROOT/p)==digest
 manifest=json.loads((SOURCE/'manifest.json').read_text());records=[];EXP.mkdir(parents=True)
 for domain in ('merl','phone'):
  for row in [r for r in manifest['rows'] if r['domain']==domain and r['split']=='train']:
   assert sha(ROOT/row['image'])==row['image_sha256'];im=cv2.imread(str(ROOT/row['image']));h,w=im.shape[:2];windows=[(0,0,w,h),*tile_windows(w,h)] if domain=='merl' else [(0,0,w,h)]
   for i,window in enumerate(windows):
    labels=crop_labels(dict(hands=[],products=row['products']),window)
    if labels is None:continue
    # Old helper uses class1 for products; export remaps to new single-class head0.
    x,y,z,t=window;name=Path(row['image']).stem+f'_{i}';image=DATA/domain/'images/train'/f'{name}.jpg';label=DATA/domain/'labels/train'/f'{name}.txt';image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
    if domain=='phone':shutil.copyfile(ROOT/row['image'],image)
    else:cv2.imwrite(str(image),im[y:t,x:z])
    label.write_text(''.join(f'0 {(a+c)/2/(z-x):.9f} {(b+d)/2/(t-y):.9f} {(c-a)/(z-x):.9f} {(d-b)/(t-y):.9f}\n' for _,(a,b,c,d) in labels))
    records.append(dict(domain=domain,subject=row['subject'],source=row['source'],frame=row['frame'],window=window,parent=row['image'],parent_sha256=row['image_sha256'],image=str(image.relative_to(ROOT)),image_sha256=sha(image),label=str(label.relative_to(ROOT)),label_sha256=sha(label),products=[b for _,b in labels]))
  (DATA/domain/'fit_only.yaml').write_text(f'path: {DATA/domain}\ntrain: images/train\nval: images/train\nnames:\n  0: handled_product\n')
 (DATA/'manifest.json').write_text(json.dumps(dict(rows=records,scope='Separate domains. Product-only labels. All product-intersecting crops must fully contain each visible reference; otherwise reject entire crop. No unreviewed hand-negative labels.'),indent=2))
 files={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()};codes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/product_domain_inference_v1.py',ROOT/'scripts/merl_tiled_inference.py',ROOT/'scripts/merl_crop_training_v1.py',ROOT/'scripts/report_real_store_video_run.py',ROOT/'scripts/run_real_product_runtime_v4.py']}
 plan=dict(input_hashes=files,code_hashes=codes,source_manifest_sha256=sha(SOURCE/'manifest.json'),reservation_sha256=sha(ROOT/'outputs/detector_data_expansion_v1/reservation.json'),baselines={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in BASELINES.items()},settings=dict(merl=dict(epochs=20,imgsz=960,batch=4,threads=4,lr0=.0003,mosaic=0,close_mosaic=0,degrees=10,translate=.05,scale=.1,flipud=.5),phone=dict(epochs=20,imgsz=480,batch=4,threads=2,lr0=.0003,mosaic=.25,close_mosaic=5,degrees=5,translate=.05,scale=.15,flipud=0)),common=dict(seed=42,optimizer='AdamW',checkpoint='last.pt after fixed20 epochs',confidence=.25,match_iou=.5),class_adaptation='MERL warmstart2 classes -> dataset1: incompatible final classification output weights are reinitialized by Ultralytics; transfer compatible backbone/neck/head layers only. New class0 is handled_product, never visible_hand. Phone warmstart1 class, same held/handled product semantic target. No candidate hand output.',inference=dict(merl='960 full pass + four512 tiles, modelNMS.45, merge.45, internal-edge2px rejection, identical methods and canonical product class1 merger for both weights. Original class1 selected before mapping; candidate class0 selected before mapping.',phone='480 per actual historical baseline runtime window, NMS.5; existing full-window global merge unchanged. Person/search windows fixed, no new person inference.'),evaluation=dict(merl='25 reserved images,25products19small. Complete class only. Same-camera AI development check, not final independent accuracy. Score once after both final checkpoints/runner are frozen. Gate totalTP strictly improves or FP strictly decreases with TP>= and FP<=baseline, small matches>=, negativeFP<=, per-subject TP>=FP<=. All required.',phone='Same related-footage runtime5 and regression10 panels; gates TP>=,FP<= on each and strict improvement on at least one panel. Original50 runtime moments are training-fit-only and must not regress TP/FP as additional safeguard; never presented as independent validation.'),clip_windows=dict(merl={'4':[1939,2029],'13':[758,848],'17':[743,833],'19':[1519,1609]},phone={'IMG_1467':[1520,1610],'IMG_1471':[1535,1625]}),default_changed=False,scope='Fixed product-only experiments. Changes include data expansion and MERL head adaptation, not a pure data ablation. No contact, ownership, pickup/return or concealment predictions; no automatic promotion even if gates pass.')
 (EXP/'plan.json').write_text(json.dumps(plan,indent=2));print('Prepared', {d:sum(r['domain']==d for r in records) for d in ('merl','phone')},flush=True)

def train(domain):
 plan=json.loads((EXP/'plan.json').read_text());p=plan['settings'][domain];assert sha(BASELINES[domain])==plan['baselines'][domain]['sha256'];assert not (EXP/domain/'training').exists();torch.set_num_threads(p['threads']);model=YOLO(str(BASELINES[domain]))
 def progress(trainer):(EXP/domain/'progress.json').write_text(json.dumps(dict(epoch=int(trainer.epoch)+1,epochs=p['epochs'])))
 (EXP/domain).mkdir(exist_ok=True);model.add_callback('on_train_epoch_end',progress)
 settings={k:v for k,v in p.items() if k!='threads'}
 model.train(data=str(DATA/domain/'fit_only.yaml'),patience=0,workers=0,device='cpu',seed=42,deterministic=True,optimizer='AdamW',fliplr=.5,cache=False,amp=False,plots=False,val=False,project=str(EXP/domain),name='training',**settings)
 weight=EXP/domain/'training/weights/last.pt';candidate=YOLO(str(weight));assert candidate.names=={0:'handled_product'}
 (EXP/domain/'checkpoint.json').write_text(json.dumps(dict(weight=str(weight.relative_to(ROOT)),sha256=sha(weight),class_names=candidate.names,epochs=p['epochs'],selection='fixed_final_checkpoint',training_complete=True),indent=2));print(domain,'COMPLETE',flush=True)
if __name__=='__main__':
 prepare() if sys.argv[1]=='prepare' else train(sys.argv[1])
