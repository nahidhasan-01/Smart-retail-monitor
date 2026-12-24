"""Extract raw shelf-interaction pilot frames by sequential decoding."""
import json
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_contact_pilot_v1'
SAMPLES={'32':[2440,2460,2475,2490,2535,2570,2605,2635],
         '33':[380,395,410,450,465,480,570,590,650,675,690,710],
         '34':[2330,2345,2360,2375,2545,2560,2580,2600]}

def main():
 if OUT.exists():raise ValueError('Refusing to overwrite pilot')
 (OUT/'raw').mkdir(parents=True);(OUT/'coordinate_views').mkdir();rows=[]
 for subject,wanted in SAMPLES.items():
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';cap=cv2.VideoCapture(str(source));f=0;digest=sha(source)
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f in wanted:
    name=f'{subject}_{f:06}.jpg';path=OUT/'raw'/name
    if not cv2.imwrite(str(path),im):raise ValueError('Image write failed')
    view=im.copy()
    for x in range(0,920,50):
     cv2.line(view,(x,0),(x,679),(120,120,120),1);cv2.putText(view,str(x),(x+2,180),0,.4,(0,255,255),1)
    for y in range(0,680,50):
     cv2.line(view,(0,y),(919,y),(120,120,120),1);cv2.putText(view,str(y),(2,y+13),0,.4,(0,255,255),1)
    cv2.putText(view,f'S{subject} frame{f} | coordinates full frame',(10,25),0,.6,(0,255,255),2)
    cv2.imwrite(str(OUT/'coordinate_views'/name),view)
    rows.append(dict(subject=subject,split='train_pilot' if subject=='32' else 'check_pilot',frame=f,source=str(source.relative_to(ROOT)),source_sha256=digest,image=f'raw/{name}',image_sha256=sha(path),width=920,height=680,indexing='zero_based_decoded_frame'))
   f+=1
  cap.release()
 (OUT/'samples.json').write_text(json.dumps(rows,indent=2));print('Extracted',len(rows),'full-frame raw samples')
if __name__=='__main__':main()
