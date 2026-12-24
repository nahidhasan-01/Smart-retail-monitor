"""Prediction-free expansion and reserved subject cohort; preserve historical datasets."""
import json,csv,cv2,numpy as np
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/detector_data_expansion_v1'
def main():
 if OUT.exists():raise ValueError('Refuse overwrite')
 (OUT/'raw').mkdir(parents=True);rows=[]
 for subject,split in [(s,'train') for s in [3,7,11,15]]+[(s,'reserved_check') for s in [4,13,17,19]]:
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';cap=cv2.VideoCapture(str(source));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fractions=[.15,.30,.45,.60,.75,.90] if split=='train' else [.10,.20,.30,.40,.50,.60,.70,.80,.90,.95];wanted={round((n-1)*v) for v in fractions};f=0;tiles=[]
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Decode ended')
   if f in wanted:
    name=f'merl_{subject}_{f:06}.jpg';dest=OUT/'raw'/name;cv2.imwrite(str(dest),im);rows.append(dict(domain='merl',subject=str(subject),source=str(source.relative_to(ROOT)),source_sha256=sha(source),frame=f,split=split,image_path=str(dest.relative_to(ROOT)),image_sha256=sha(dest),width=920,height=680));pic=cv2.resize(im,(460,340));cv2.putText(pic,f'{subject} f{f}',(6,26),0,.7,(0,0,255),2);tiles.append(pic)
   f+=1
  cap.release()
  for j in range(0,len(tiles),6):
   chunk=tiles[j:j+6];chunk+=[np.zeros_like(tiles[0])]*(6-len(chunk));cv2.imwrite(str(OUT/f'merl_{subject}_{j//6}.jpg'),np.vstack([np.hstack(chunk[k:k+2]) for k in [0,2,4]]))
 # Real clips share an unconfirmed recording-session group; no independent holdout claim.
 old=json.loads((ROOT/'data/retail/real_held_products_development_v4/frames.json').read_text());used={(r['source'],r['frame']) for r in old}
 for stem in [f'IMG_{s}' for s in range(1467,1472)]:
  source=ROOT/f'data/raw/{stem}.MOV';cap=cv2.VideoCapture(str(source));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));proposals=list(csv.DictReader(open(ROOT/f'outputs/real_store_video_runs/run_10d0c16e/{stem}/crop_proposals.csv')));chosen=[]
  for frac in [.18,.38,.62,.82]:
   viable=[r for r in proposals if (str(source.relative_to(ROOT)),int(r['frame'])) not in used];r=min(viable,key=lambda r:abs(int(r['frame'])-round((n-1)*frac)));chosen.append(r);used.add((str(source.relative_to(ROOT)),int(r['frame'])))
  wanted={int(r['frame']) for r in chosen};f=0;tiles=[]
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Decode ended')
   if f in wanted:
    r=next(r for r in chosen if int(r['frame'])==f);a,b,c,d=[int(r[k]) for k in ['x1','y1','x2','y2']];crop=im[b:d,a:c];assert crop.shape[:2]==(480,480);name=f'{stem}_{f:06}.jpg';dest=OUT/'raw'/name;cv2.imwrite(str(dest),crop);rows.append(dict(domain='phone',subject=stem,source=str(source.relative_to(ROOT)),source_sha256=sha(source),frame=f,split='related_development_train',session_group='unconfirmed_recording_session',crop_xyxy=[a,b,c,d],image_path=str(dest.relative_to(ROOT)),image_sha256=sha(dest),width=480,height=480));pic=crop.copy();cv2.putText(pic,f'{stem} f{f}',(6,26),0,.65,(0,0,255),2);tiles.append(pic)
   f+=1
  cap.release();cv2.imwrite(str(OUT/f'{stem}.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
 (OUT/'samples.json').write_text(json.dumps(dict(rows=rows,scope='Raw selection before new model inference; MERL checks4/13/17/19 reserved for next frozen experiment. Phone frames are related development, no independent check. Subjects35-41 untouched.'),indent=2));print('Prepared',len(rows),'raw images',flush=True)
if __name__=='__main__':main()
