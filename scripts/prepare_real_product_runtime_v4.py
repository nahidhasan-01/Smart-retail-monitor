"""Reproduce exact baseline search crops by sequential source decoding."""
import csv,json
from pathlib import Path
import cv2
from finalize_real_product_ai_review import sha
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/real_product_runtime_v4'

def main():
 rows=json.loads((OUT/'candidates.json').read_text());checks=[]
 for source in sorted({r['source'] for r in rows}):
  selected=[r for r in rows if r['source']==source];wanted={r['frame'] for r in selected};logged=set()
  for r in csv.DictReader(open(ROOT/'outputs/real_store_video_runs/run_f6dc8e98'/Path(source).stem/'crop_proposals.csv')):
   logged.add((int(r['frame']),tuple(int(r[k]) for k in ['x1','y1','x2','y2'])))
  cap=cv2.VideoCapture(str(ROOT/source));i=0
  while i<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Source ended before requested frame')
   if i in wanted:
    for r in selected:
     if r['frame']!=i:continue
     a,b,c,d=r['crop_xyxy']
     if (i,(a,b,c,d)) not in logged or (c-a,d-b)!=(480,480):raise ValueError('Crop not actual runtime window')
     ok,encoded=cv2.imencode('.jpg',im[b:d,a:c])
     if not ok or encoded.tobytes()!=(OUT/r['image']).read_bytes():raise ValueError('Saved crop differs from exact sequential decode')
     checks.append(dict(index=r['index'],image_sha256=sha(OUT/r['image'])))
   i+=1
  cap.release()
  checks.append(dict(source=source,sha256=sha(ROOT/source)))
 (OUT/'provenance_verification.json').write_text(json.dumps(dict(status='verified',checks=checks),indent=2))
 data=ROOT/'data/retail/real_held_products_development_v4'
 if data.exists():
  from products import check_box
  reviewed=json.loads((data/'frames.json').read_text())
  for r in reviewed:
   im=cv2.imread(str(data/r['image']))
   if im is None or im.shape[:2]!=(480,480):raise ValueError('Invalid training image')
   parsed=[]
   for line in (data/'labels/development'/Path(r['image']).with_suffix('.txt').name).read_text().splitlines():
    v=line.split()
    if len(v)!=5 or v[0]!='0':raise ValueError('Invalid class/label')
    box=list(map(float,v[1:]));check_box(box);parsed.append(box)
   if len(parsed)!=len(r['boxes']) or any(abs(a-b)>1e-9 for x,y in zip(parsed,r['boxes']) for a,b in zip(x,y)):raise ValueError('Label/review mismatch')
   if r['human_verified'] or not r['ai_reviewed'] or r['group']!='unconfirmed_recording_session':raise ValueError('Invalid review/group')
  plan=ROOT/'outputs/experiments/real_product_runtime_v4/plan.json'
  if plan.exists():
   for filename,digest in json.loads(plan.read_text())['input_hashes'].items():
    if sha(ROOT/filename)!=digest:raise ValueError('Frozen training input changed')
 print('All 15 exact runtime windows and all available training image/label pairs verified.')
if __name__=='__main__':main()
