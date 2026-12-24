"""Add nearby raw detail-review frames and context before model comparison."""
import json,cv2
from pathlib import Path
from run_real_store_videos import ROOT,sha
from prepare_merl_tile_review_v1 import OUT
WINDOWS=[('23',2511),('30',873),('31',3683)]
def main():
 path=OUT/'samples.json';manifest=json.loads(path.read_text())
 if 'enrichment' in manifest:raise ValueError('Refuse overwrite enrichment')
 (OUT/'context').mkdir();extra=[];clips=[]
 for subject,center in WINDOWS:
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';wanted={center-15,center+15};start,end=center-45,center+45;cap=cv2.VideoCapture(str(source));file=OUT/'context'/f'{subject}.mp4';writer=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*'mp4v'),30,(920,680));f=0;n=0;digest=sha(source)
  while f<=end:
   ok,im=cap.read()
   if not ok:raise ValueError('Early source end')
   if f>=start:writer.write(im);n+=1
   if f in wanted:
    name=f'{subject}_{f:06}.jpg';p=OUT/'raw'/name;cv2.imwrite(str(p),im);extra.append(dict(subject=subject,source=str(source.relative_to(ROOT)),source_sha256=digest,frame=f,image=f'raw/{name}',image_sha256=sha(p),width=920,height=680,selection='prediction_free_tiny_product_context'))
   f+=1
  cap.release();writer.release();clips.append(dict(subject=subject,source=str(source.relative_to(ROOT)),start_frame=start,end_frame=end,file=str(file.relative_to(OUT)),frames=n))
 manifest['rows']+=extra;manifest['enrichment']='Six adjacent raw frames around visible small-item anchors, selected before any inference. Correlated targets, not independent events.';manifest['context_windows']=clips;path.write_text(json.dumps(manifest,indent=2));print('Saved',len(manifest['rows']),'review frames and',sum(r['frames'] for r in clips),'context frames')
if __name__=='__main__':main()
