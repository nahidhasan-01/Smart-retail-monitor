"""Prediction-free shelf-interaction enrichment before check-set inference."""
import json,cv2
from pathlib import Path
from run_real_store_videos import ROOT,sha
from prepare_merl_fullframe_v2 import OUT
CENTERS={'27':2437,'28':1811,'29':2683}
def main():
 path=OUT/'samples.json';manifest=json.loads(path.read_text())
 if 'check_enrichment' in manifest:raise ValueError('Refusing duplicate enrichment')
 extra=[]
 for subject,center in CENTERS.items():
  source=ROOT/f'data/MERL_Shopping_Dataset/videos/{subject}_1_crop.mp4';wanted={center+d for d in [-150,-75,75,150]};cap=cv2.VideoCapture(str(source));f=0;digest=sha(source)
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early raw end')
   if f in wanted:
    name=f'{subject}_{f:06}.jpg';p=OUT/'raw'/name;cv2.imwrite(str(p),im);extra.append(dict(subject=subject,split='check',source=str(source.relative_to(ROOT)),source_sha256=digest,frame=f,image=f'raw/{name}',image_sha256=sha(p),width=920,height=680,selection='prediction_free_interaction_enrichment'))
   f+=1
  cap.release()
 manifest['rows'].extend(extra);manifest['check_enrichment']=dict(centers=CENTERS,offsets=[-150,-75,75,150],reason='Initial raw review found mostly distant/empty-hand check frames; enrich visible shelf interaction before any model predictions. Diagnostic mixture, not natural event prevalence.');path.write_text(json.dumps(manifest,indent=2));print(len(extra),'enriched check frames; total',len(manifest['rows']))
if __name__=='__main__':main()
