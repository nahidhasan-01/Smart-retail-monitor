"""Sample raw short sequences from existing MERL review anchors, before new links."""
import json,cv2,numpy as np
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_association_review_v3'
SEQUENCES={32:[560,1120,1960],33:[514,2316,3088,1287],34:[1062,2391,2922,1328]}
def main():
 if OUT.exists():raise ValueError('Refuse overwrite raw review')
 OUT.mkdir();rows=[]
 for subject,centers in SEQUENCES.items():
  path=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';wanted={c+delta:(c,delta) for c in centers for delta in [-10,0,10]};cap=cv2.VideoCapture(str(path));frame=0
  while frame<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early decode end')
   if frame in wanted:
    center,delta=wanted[frame];key=f'{subject}_{center}';name=f'{key}_{frame}.jpg';cv2.imwrite(str(OUT/name),im);rows.append(dict(index=len(rows),sequence=key,subject=str(subject),source=str(path.relative_to(ROOT)),source_sha256=sha(path),frame=frame,image=name,image_sha256=sha(OUT/name),role='development' if subject==32 else 'check'))
   frame+=1
  cap.release()
 for subject,centers in SEQUENCES.items():
  for center in centers:
   key=f'{subject}_{center}';group=sorted([r for r in rows if r['sequence']==key],key=lambda r:r['frame']);images=[]
   for r in group:
    im=cv2.imread(str(OUT/r['image']))[260:680,:].copy();cv2.putText(im,f'{r["index"]}: {key} f{r["frame"]} | raw y260..680',(5,20),0,.6,(0,0,255),2);images.append(im)
   cv2.imwrite(str(OUT/f'contact_{key}.jpg'),np.vstack(images))
 (OUT/'candidates.json').write_text(json.dumps(rows,indent=2));print('Saved',len(rows),'raw frames in11 sequences')
if __name__=='__main__':main()
