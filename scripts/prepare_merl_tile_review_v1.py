"""Prediction-free new-subject frames for fixed-weight tiled inference comparison."""
import json,cv2,numpy as np
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_tile_review_v1'
SUBJECTS=[23,30,31];FRACTIONS=[.1,.2,.3,.4,.5,.6,.7,.8,.9]
def main():
 if OUT.exists():raise ValueError('Refusing overwrite')
 (OUT/'raw').mkdir(parents=True);rows=[];inventory=json.loads((ROOT/'outputs/merl_transfer_review_v1/inventory.json').read_text())['sources']
 for subject in SUBJECTS:
  info=next(r for r in inventory if Path(r['source']).name==f'{subject}_1_crop.mp4');n=info['decoded_frames'];wanted={100,*[round((n-1)*fraction) for fraction in FRACTIONS]};cap=cv2.VideoCapture(str(ROOT/info['source']));f=0;tiles=[]
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f in wanted:
    name=f'{subject}_{f:06}.jpg';p=OUT/'raw'/name;cv2.imwrite(str(p),im);rows.append(dict(subject=str(subject),source=info['source'],source_sha256=info['sha256'],frame=f,image=f'raw/{name}',image_sha256=sha(p),width=920,height=680));tile=cv2.resize(im,(460,340));cv2.putText(tile,f'S{subject} f{f}',(5,25),0,.7,(0,0,255),2);tiles.append(tile)
   f+=1
  cap.release()
  for k in range(0,len(tiles),6):
   chunk=tiles[k:k+6];chunk+=[np.zeros_like(tiles[0])]*(6-len(chunk));cv2.imwrite(str(OUT/f'contact_{subject}_{k//6}.jpg'),np.vstack([np.hstack(chunk[i:i+2]) for i in range(0,6,2)]))
 (OUT/'samples.json').write_text(json.dumps(dict(subjects=SUBJECTS,fractions=FRACTIONS,rows=rows,scope='New subjects for joint-detector comparison. Same camera, AI labels; not independent human/final accuracy. No new training or reserved35-41 use.'),indent=2));print(len(rows),'raw samples')
if __name__=='__main__':main()
