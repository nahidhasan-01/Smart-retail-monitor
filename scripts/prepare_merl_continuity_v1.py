"""Prepare dense raw tracking windows without showing prediction overlays."""
import json,cv2,numpy as np
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_product_continuity_review_v1'
WINDOWS=[('32',2520,'development'),('33',514,'check'),('34',2391,'check')]
def main():
 if OUT.exists():raise ValueError('Refuse overwrite dense review')
 OUT.mkdir();rows=[]
 for subject,center,role in WINDOWS:
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';cap=cv2.VideoCapture(str(source));i=0;digest=sha(source);group=[]
  while i<=center+20:
   ok,im=cap.read()
   if not ok:raise ValueError('Early decode end')
   if i>=center-20:
    name=f'{subject}_{i:06}.jpg';cv2.imwrite(str(OUT/name),im);r=dict(sequence=f'{subject}_{center}',subject=subject,role=role,frame=i,image=name,image_sha256=sha(OUT/name),source=str(source.relative_to(ROOT)),source_sha256=digest,keyframe=(i-(center-20))%5==0);rows.append(r);group.append(r)
   i+=1
  cap.release();keytiles=[]
  for r in group:
   if not r['keyframe']:continue
   im=cv2.imread(str(OUT/r['image']));tile=im[260:680].copy();cv2.putText(tile,f'{subject} frame{r["frame"]} RAW y260..680',(5,20),0,.6,(0,0,255),2);keytiles.append(tile)
  for start in range(0,len(keytiles),3):cv2.imwrite(str(OUT/f'keys_{subject}_{start//3}.jpg'),np.vstack(keytiles[start:start+3]))
 (OUT/'candidates.json').write_text(json.dumps(dict(windows=WINDOWS,rows=rows),indent=2));print('Saved',len(rows),'raw frames,27 keyframes')
if __name__=='__main__':main()
