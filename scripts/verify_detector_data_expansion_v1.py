"""Verify source reproduction, frozen reservation, class scope and YOLO exports."""
import json,csv,re,cv2,math
from pathlib import Path
from collections import Counter
from run_real_store_videos import ROOT,sha
from build_detector_data_expansion_v1 import OUT,DATA,LABEL,validate

def main():
 reservation=json.loads((OUT/'reservation.json').read_text());manifest=json.loads((DATA/'manifest.json').read_text());new=json.loads(LABEL.read_text())['rows'];validate(new)
 for p,digest in reservation['input_hashes'].items():
  if sha(ROOT/p)!=digest:raise ValueError('Frozen input changed: '+p)
 for p,digest in reservation['source_hashes'].items():assert sha(ROOT/p)==digest
 prior_merl=ROOT/'data/retail/merl_fullframe_v2/frames.json';prior_phone=ROOT/'data/retail/real_held_products_development_v4/frames.json'
 assert sha(prior_merl)==reservation['prior_merl_training_manifest_sha256'];assert sha(prior_phone)==reservation['prior_phone_training_manifest_sha256']
 # Replay every new sample from sequentially decoded source frames; phone crop must be an actual logged runtime window.
 raw_count=0
 for source in {r['source'] for r in new}:
  rows=[r for r in new if r['source']==source];wanted={r['frame']:r for r in rows};logged=None
  if rows[0]['domain']=='phone':
   stem=Path(source).stem;logged={(int(r['frame']),tuple(int(r[k]) for k in ('x1','y1','x2','y2'))) for r in csv.DictReader(open(ROOT/f'outputs/real_store_video_runs/run_10d0c16e/{stem}/crop_proposals.csv'))}
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read();assert ok
   if f in wanted:
    r=wanted[f]
    if r['domain']=='phone':
     a,b,c,d=r['crop_xyxy'];assert (f,(a,b,c,d)) in logged;im=im[b:d,a:c]
    assert im.shape[:2]==(r['height'],r['width']);ok,data=cv2.imencode('.jpg',im);assert ok and data.tobytes()==(ROOT/r['image_path']).read_bytes();raw_count+=1
   f+=1
  cap.release()
 # Every product-only label must preserve the full source reference box.
 seen=set();train_subjects=set();check_subjects=set();new_usable={(r['domain'],r['subject'],r['frame']) for r in new if r['product_complete']};export_new=set()
 for r in manifest['rows']:
  for key in ('image','label'):assert sha(ROOT/r[key])==r[key+'_sha256']
  assert sha(ROOT/r['parent_image'])==r['parent_sha256'];im=cv2.imread(str(ROOT/r['image']));assert im.shape[:2]==(r['height'],r['width'])
  key=(r['domain'],r['source'],r['frame'],tuple(r.get('crop_xyxy') or []));assert key not in seen;seen.add(key)
  if r['domain']=='merl':(check_subjects if r['split']=='reserved_check' else train_subjects).add(r['subject'])
  else:assert r['split']=='train' and r['session_group']=='unconfirmed_recording_session'
  lines=(ROOT/r['label']).read_text().splitlines();assert len(lines)==len(r['products'])
  for line,(a,b,c,d) in zip(lines,r['products']):
   values=list(map(float,line.split()));expected=[0,(a+c)/2/r['width'],(b+d)/2/r['height'],(c-a)/r['width'],(d-b)/r['height']];assert len(values)==5 and all(math.isfinite(x) for x in values) and max(abs(x-y) for x,y in zip(values,expected))<1e-8
  if r['origin']=='new_ai_review':export_new.add((r['domain'],r['subject'],r['frame']))
 assert export_new==new_usable and not train_subjects&check_subjects;assert check_subjects==set(reservation['check_subjects'])
 # Whole subjects excluded from all warm-start joint training manifests.
 for p in ['data/retail/merl_fullframe_v1/frames.json','data/retail/merl_fullframe_v2/frames.json']:
  rows=json.loads((ROOT/p).read_text())['train'];assert not check_subjects&{r['subject'] for r in rows}
 assert not (train_subjects|check_subjects)&{str(i) for i in range(35,42)}
 for domain in ('merl','phone'):
  yaml=(DATA/domain/'fit_only.yaml').read_text();assert 'val: images/train\n' in yaml and 'reserved_check' not in yaml and 'visible_hand' not in yaml
 for r in manifest['excluded_new']:assert not r['product_complete'] and (r['domain'],r['subject'],r['frame']) not in export_new
 # Recompute all audit counts against historical predictions; references are unchanged.
 audit=json.loads((OUT/'error_audit.json').read_text());from report_real_store_video_run import score
 totals=Counter()
 for r in audit['cases']:
  counts=score(r['reference_boxes'],[(p['box'],p['confidence']) for p in r['predictions']]);assert counts==r['counts'];totals.update(counts);assert sha(ROOT/r['image_path'])==r['image_sha256'] and not r['eligible_for_training']
 assert all(totals[k]==audit['summary'][k] for k in ('tp','fp','fn'))
 # Existing model checkpoints must still match their historical experiment reports.
 models={}
 for report_path,weight_key,digest_key in [('outputs/experiments/merl_crop_training_v1/report.json',None,'weight_sha256'),('outputs/experiments/merl_fullframe_v2/report.json','weight','weight_sha256'),('outputs/experiments/real_product_runtime_v4/report.json','candidate','candidate_sha256')]:
  old=json.loads((ROOT/report_path).read_text());weight=ROOT/old[weight_key] if weight_key else ROOT/'outputs/experiments/merl_crop_training_v1/training/weights/last.pt';assert sha(weight)==old[digest_key];models[str(weight.relative_to(ROOT))]=old[digest_key]
 assert 'Ran 127 tests' in (OUT/'tests.log').read_text() and 'OK' in (OUT/'tests.log').read_text()
 # Prior default pointers/checkpoints preserved by reference; no new inference/training paths exist here.
 assert reservation['status']=='reserved_unscored' and not reservation['new_check_predictions_generated'] and not reservation['new_model_training_started']
 for link in re.findall(r'(?:href|src)="([^"]+)"',(OUT/'index.html').read_text()):assert (OUT/link).exists(),link
 result=dict(status='passed',new_raw_images_reproduced=raw_count,exported_pairs=len(manifest['rows']),new_usable_images=len(export_new),excluded_new_images=len(manifest['excluded_new']),summary=manifest['summary'],new_check_status='reserved_unscored',preserved_checkpoint_sha256=models,tests_passed=127,model_training_started=False,default_changed=False,human_verified=False,scope='Structural/provenance/split checks. This is not human certification of annotation accuracy.')
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
