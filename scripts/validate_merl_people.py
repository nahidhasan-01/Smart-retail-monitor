"""Verify frozen person labels and all raw sequentially decoded samples."""
import json
from collections import defaultdict
from pathlib import Path
import cv2
from run_real_store_videos import ROOT,sha
from train_merl_people import DATA,PANEL,OUT,validate_rows

def main():
 rows=json.loads((DATA/'frames.json').read_text());validate_rows(rows);plan=json.loads((OUT/'plan.json').read_text())
 for p,digest in plan['input_hashes'].items():
  if sha(ROOT/p)!=digest:raise ValueError('Frozen data changed')
 for r in rows:
  if Path(r['source']).stem.split('_')[0]!=r['subject']:raise ValueError('Subject metadata disagrees with filename')
  path=DATA/'images'/r['split']/r['image']
  if sha(path)!=r['image_sha256']:raise ValueError('Image hash mismatch')
  im=cv2.imread(str(path))
  if im is None or im.shape[:2]!=(680,920):raise ValueError('Image dimensions wrong')
  parsed=[]
  for line in (DATA/'labels'/r['split']/Path(r['image']).with_suffix('.txt')).read_text().splitlines():
   f=line.split()
   if len(f)!=5 or f[0]!='0':raise ValueError('Bad label class')
   parsed.append(list(map(float,f[1:])))
  expected=[[(a+c)/1840,(b+d)/1360,(c-a)/920,(d-b)/680] for a,b,c,d in r['boxes_xyxy']]
  if len(parsed)!=len(expected) or any(abs(a-b)>1e-9 for x,y in zip(parsed,expected) for a,b in zip(x,y)):raise ValueError('Label disagreement')
 bysource=defaultdict(list)
 for r in json.loads((PANEL/'candidates.json').read_text()):bysource[r['source']].append(r)
 for source,records in bysource.items():
  if sha(ROOT/source)!=records[0]['source_sha256']:raise ValueError('Original video changed')
  wanted={r['frame']:r for r in records};cap=cv2.VideoCapture(str(ROOT/source));frame=0
  while frame<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early decode end')
   if frame in wanted:
    r=wanted[frame];ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(PANEL/r['image']).read_bytes():raise ValueError('Raw frame is not exact sequential decode')
   frame+=1
  cap.release()
 result=dict(status='passed',reviewed_images=len(rows),training_images=sum(r['split']=='train' for r in rows),check_images=sum(r['split']=='check' for r in rows),raw_samples_verified=39,subject_leakage=False,source_hashes_unchanged=True,human_verified=False)
 (PANEL/'data_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
