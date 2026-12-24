"""Raw full-frame annotation expansion; subject-separated complete context clips."""
import json,cv2,numpy as np
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/merl_fullframe_review_v1'
WINDOWS={'10':(400,850),'14':(500,950),'20':(1250,1700),'26':(450,900)}
def main():
 if OUT.exists():raise ValueError('Refusing overwrite')
 (OUT/'raw').mkdir(parents=True);(OUT/'context').mkdir();rows=[];clips=[]
 for subject,(a,b) in WINDOWS.items():
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';digest=sha(source);wanted={100,*range(a,b+1,50)};cap=cv2.VideoCapture(str(source));writer=cv2.VideoWriter(str(OUT/'context'/f'{subject}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(920,680));f=0;tiles=[];n=0
  if not writer.isOpened():raise ValueError('Cannot open writer')
  while f<=b:
   ok,im=cap.read()
   if not ok:raise ValueError('Early end')
   if a<=f<=b:writer.write(im);n+=1
   if f in wanted:
    name=f'{subject}_{f:06}.jpg';p=OUT/'raw'/name;cv2.imwrite(str(p),im);rows.append(dict(subject=subject,split='train',source=str(source.relative_to(ROOT)),source_sha256=digest,frame=f,image=f'raw/{name}',image_sha256=sha(p),width=920,height=680));tile=cv2.resize(im,(460,340));cv2.putText(tile,f'S{subject} frame{f}',(5,25),0,.7,(0,0,255),2);tiles.append(tile)
   f+=1
  cap.release();writer.release();clips.append(dict(subject=subject,start=a,end=b,file=f'context/{subject}.mp4',frames=n))
  for k in range(0,len(tiles),6):
   chunk=tiles[k:k+6];chunk+=[np.zeros_like(tiles[0])]*(6-len(chunk));cv2.imwrite(str(OUT/f'contact_{subject}_{k//6}.jpg'),np.vstack([np.hstack(chunk[i:i+2]) for i in range(0,6,2)]))
 (OUT/'samples.json').write_text(json.dumps(dict(rows=rows,context_clips=clips),indent=2));print(len(rows),'raw samples,',sum(c['frames'] for c in clips),'context frames')
if __name__=='__main__':main()
