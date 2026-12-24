"""Diagnostic side-by-side product candidates on fixed original-source windows."""
import json,csv,cv2,torch
from pathlib import Path
from ultralytics import YOLO
from run_real_store_videos import ROOT,sha,merge
from train_product_domains_v1 import EXP,BASELINES
from evaluate_product_domains_v1 import OUT,draw
from product_domain_inference_v1 import predict_products

def phone_predict(model,image,windows):
 rows=[]
 if windows:
  predictions=model.predict([image[b:d,a:c] for a,b,c,d in windows],conf=.25,iou=.5,imgsz=480,device='cpu',verbose=False)
  for (a,b,c,d),prediction in zip(windows,predictions):
   for x,y,z,t,confidence,cls in prediction.boxes.data.tolist():
    assert int(cls)==0;rows.append([x+a,y+b,z+a,t+b,confidence,0])
 return [dict(box=list(map(float,r[:4])),confidence=float(r[4]),class_id=1,origin='historical_person_search_window') for r in merge(rows)]

def main():
 if (EXP/'render_report.json').exists():raise ValueError('Refuse overwrite completed render')
 plan=json.loads((EXP/'plan.json').read_text());requested=json.loads(json.dumps(plan['clip_windows']));adjustments=[]
 for stem,window in plan['clip_windows']['phone'].items():
  summary=json.loads((ROOT/f'outputs/real_store_video_runs/run_f6dc8e98/{stem}/summary.json').read_text());last=summary['frames_processed']-1
  if window[1]>last:adjustments.append(dict(source=stem,requested_last=window[1],actual_last=last,reason='Requested diagnostic window exceeds previously verified decoded source end'));window[1]=last
 evaluation=json.loads((EXP/'evaluation_plan.json').read_text());torch.set_num_threads(4);clips=[]
 models={d:{'baseline':YOLO(str(BASELINES[d])),'candidate':YOLO(str(ROOT/evaluation['weights'][d]['weight']))} for d in ('merl','phone')}
 frozen=dict(runner_sha256=sha(Path(__file__)),inference_sha256=sha(ROOT/'scripts/product_domain_inference_v1.py'),evaluation_plan_sha256=sha(EXP/'evaluation_plan.json'),windows=plan['clip_windows'],requested_windows=requested,window_adjustments=adjustments,source_hashes={})
 for domain,by_source in plan['clip_windows'].items():
  for stem in by_source:
   source=ROOT/(f'data/MERL_Shopping_Dataset/videos/{stem}_1_crop.mp4' if domain=='merl' else f'data/raw/{stem}.MOV');frozen['source_hashes'][str(source.relative_to(ROOT))]=sha(source)
 (EXP/'render_plan.json').write_text(json.dumps(frozen,indent=2))
 for domain,windows_by_source in plan['clip_windows'].items():
  for stem,(lo,hi) in windows_by_source.items():
   source=ROOT/(f'data/MERL_Shopping_Dataset/videos/{stem}_1_crop.mp4' if domain=='merl' else f'data/raw/{stem}.MOV');frozen['source_hashes'][str(source.relative_to(ROOT))]=sha(source);bounds={}
   if domain=='phone':
    for r in csv.DictReader(open(ROOT/f'outputs/real_store_video_runs/run_f6dc8e98/{stem}/crop_proposals.csv')):
     f=int(r['frame'])
     if lo<=f<=hi:bounds.setdefault(f,[]).append([int(r[k]) for k in ('x1','y1','x2','y2')])
   cap=cv2.VideoCapture(str(source));f=0;writer=None;exports=[];name=f'{domain}_{stem}_comparison.mp4';output=OUT/name
   while f<=hi:
    ok,im=cap.read();assert ok
    if f>=lo:
     panels=[]
     for mode,model in models[domain].items():
      if domain=='merl':pred=predict_products(model,im,1 if mode=='baseline' else 0)['candidate']
      else:pred=phone_predict(model,im,bounds.get(f,[]))
      panels.append(draw(im,pred,f'{domain} {mode} | {stem} frame {f}'));exports.append(dict(frame=f,mode=mode,predictions=pred,search_windows=bounds.get(f,[]) if domain=='phone' else None))
     pic=cv2.hconcat(panels)
     if writer is None:frame_size=(pic.shape[1],pic.shape[0]);writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),30,(pic.shape[1],pic.shape[0]));assert writer.isOpened()
     writer.write(pic)
     if f==(lo+hi)//2:cv2.imwrite(str(OUT/f'{domain}_{stem}_preview.jpg'),pic)
    f+=1
   cap.release();assert writer is not None;writer.release();(OUT/f'{domain}_{stem}_detections.json').write_text(json.dumps(exports,indent=2));check=cv2.VideoCapture(str(output));n=0
   while True:
    ok,pic=check.read()
    if not ok:break
    n+=1
   check.release();assert n==hi-lo+1;clips.append(dict(domain=domain,source=str(source.relative_to(ROOT)),first_frame=lo,last_frame=hi,frames=n,file=name,sha256=sha(output),width=frame_size[0],height=frame_size[1],fps=30));print('Verified',name,n,flush=True)
 (EXP/'render_report.json').write_text(json.dumps(dict(clips=clips,frames=sum(r['frames'] for r in clips),scope='Original decoded-frame predictions, no audio. Approximate nominal30FPS display; diagnostic windows are not additional ground truth. No tracking/ownership/actions.'),indent=2))
if __name__=='__main__':main()
