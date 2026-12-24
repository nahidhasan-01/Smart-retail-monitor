"""Prediction-free sequential sampling for overhead person development."""
import json,cv2,numpy as np
from pathlib import Path
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_person_review_v1'
def main():
 if (OUT/'candidates.json').exists():raise ValueError('Refusing to overwrite samples')
 OUT.mkdir(exist_ok=True);inventory=json.loads((ROOT/'outputs/merl_transfer_review_v1/inventory.json').read_text())['sources'];rows=[]
 for group in [10,14,20,26,32,33,34]:
  info=next(x for x in inventory if Path(x['source']).name==f'{group}_1_crop.mp4');n=info['decoded_frames'];wanted={round((n-1)*f) for f in [.15,.35,.55,.75,.9]}
  if group<30:wanted.add(0)
  cap=cv2.VideoCapture(str(ROOT/info['source']));i=0;tiles=[]
  while i<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Source ended early')
   if i in wanted:
    idx=len(rows);name=f'{idx:02}.jpg';cv2.imwrite(str(OUT/name),im);rows.append(dict(index=idx,subject=str(group),source=info['source'],source_sha256=info['sha256'],frame=i,image=name,image_sha256=sha(OUT/name),split='train' if group<30 else 'check'))
    tile=cv2.resize(im,(460,340));cv2.putText(tile,f'{idx}: subject{group} frame{i}',(5,25),0,.65,(0,0,255),2);tiles.append(tile)
   i+=1
  cap.release()
  while len(tiles)%2:tiles.append(np.zeros((340,460,3),dtype=np.uint8))
  cv2.imwrite(str(OUT/f'contact_{group}.jpg'),np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,len(tiles),2)]))
 (OUT/'candidates.json').write_text(json.dumps(rows,indent=2));print('Saved',len(rows),'raw frames')
if __name__=='__main__':main()
