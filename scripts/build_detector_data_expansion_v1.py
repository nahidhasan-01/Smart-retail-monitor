"""Export complete product classes only; freeze separate domain datasets and checks."""
import json,math,shutil,html
from pathlib import Path
from collections import Counter
import cv2
from run_real_store_videos import ROOT,sha
OUT=ROOT/'outputs/detector_data_expansion_v1';DATA=ROOT/'data/retail/detector_data_expansion_v1';LABEL=ROOT/'scripts/annotations/detector_data_expansion_v1.json'

def validate(rows):
 seen=set();train={r['subject'] for r in rows if r['domain']=='merl' and r['split']=='train'};checks={r['subject'] for r in rows if r['split']=='reserved_check'}
 if train&checks:raise ValueError('Train/check subjects overlap')
 if (train|checks)&{str(i) for i in range(35,42)}:raise ValueError('Final reserved subjects must remain untouched')
 for r in rows:
  key=(r['domain'],r['source'],r['frame'],tuple(r.get('crop_xyxy',[])))
  if key in seen:raise ValueError('Duplicate sample')
  seen.add(key)
  if r['domain']=='phone' and (r['split']!='related_development_train' or r['session_group']!='unconfirmed_recording_session'):raise ValueError('Phone footage not independent')
  if r['human_verified'] or not r['ai_reviewed']:raise ValueError('Review status invalid')
  if r['hand_complete'] or r['joint_complete']:raise ValueError('Product annotations cannot claim hand completeness')
  for box in r['products']:
   if len(box)!=4 or not all(math.isfinite(v) for v in box):raise ValueError('Invalid box')
   a,b,c,d=box
   if not 0<=a<c<=r['width'] or not 0<=b<d<=r['height']:raise ValueError('Out of bounds')
 return True

def audit():
 from report_real_store_video_run import overlap,score
 labels=json.loads((ROOT/'scripts/annotations/merl_crop_training_v1_checks.json').read_text())['rows'];lookup={(r['subject'],r['frame']):r for r in labels};report=json.loads((ROOT/'outputs/experiments/merl_crop_training_v1/report.json').read_text());cases=[]
 notes={('2',2852):'Three boxes cover overlapping subregions of one packet; no individual box reaches IoU0.5 with full visible packet. Three FP and one FN. Duplicate/fragmented localization, not proven shelf/finger confusion.',('6',950):'Dark-packet box is too short under fixed IoU0.5 criterion; one FP and one FN. Other green packet matches. Localization failure.',('6',1900):'A small nested box remains on a correctly detected yellow packet: one extra FP. Duplicate package-part prediction.'}
 for r in report['rows']:
  if r['cohort']!='new_check':continue
  gt=lookup[r['subject'],r['frame']]
  if not gt['product_complete']:continue
  pred=[p for p in r['details']['crop_trained']['candidate'] if p['class_id']==1];counts=score(gt['products'],[(p['box'],p['confidence']) for p in pred])
  cases.append(dict(subject=r['subject'],frame=r['frame'],reference_boxes=gt['products'],predictions=pred,counts=counts,image_path=gt['image_path'],image_sha256=gt['image_sha256'],finding=notes.get((r['subject'],r['frame']),'No product matching error on this complete-class frame.'),eligible_for_training=False))
 result=dict(cases=cases,scope='Audit of consumed development checks, not new accuracy. Historical labels, weights and scores preserved. Duplicate/package-part and localization errors account for five product false positives; no product false positives on the three scored new negative frames. Clothing/finger/shelf examples are preventive controls, not established causes of these five errors.',checkpoint_sha256=report['weight_sha256'],summary=dict(tp=5,fp=5,fn=2,fragment_or_duplicate_false_boxes=4,localization_false_boxes=1))
 (OUT/'error_audit.json').write_text(json.dumps(result,indent=2))

def main():
 if DATA.exists():raise ValueError('Refuse overwrite exported dataset')
 rows=json.loads(LABEL.read_text())['rows'];validate(rows);export=[];excluded=[]
 # Retain the audited original complete frames; old check frames are never recycled into training.
 prior=json.loads((ROOT/'data/retail/merl_fullframe_v2/frames.json').read_text())['train']
 inherited=[]
 for r in prior:
  inherited.append(dict(r,domain='merl',split='train',product_complete=True,origin='inherited_v2_training',annotation_task='visible_handled_product_only'))
 real=json.loads((ROOT/'data/retail/real_held_products_development_v4/frames.json').read_text())
 for i,r in enumerate(real):
  im=cv2.imread(str(ROOT/'data/retail/real_held_products_development_v4'/r['image']));h,w=im.shape[:2];boxes=[]
  for x,y,bw,bh in r['boxes']:boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
  inherited.append(dict(r,width=w,height=h,domain='phone',subject=Path(r['source']).stem,split='related_development_train',product_complete=True,products=boxes,image_path=str(Path('data/retail/real_held_products_development_v4')/r['image']),origin='inherited_v4_training',session_group='unconfirmed_recording_session',annotation_task='visible_handled_product_only'))
 check_subjects={r['subject'] for r in rows if r['split']=='reserved_check'}
 if check_subjects&{r['subject'] for r in inherited if r['domain']=='merl'}:raise ValueError('Check subject inherited in training')
 for i,r in enumerate(inherited+rows):
  if not r['product_complete']:excluded.append(r);continue
  source=ROOT/r['image_path'];assert sha(source)==r['image_sha256'];im=cv2.imread(str(source));assert im.shape[:2]==(r['height'],r['width']);split='reserved_check' if r['split']=='reserved_check' else 'train';folder=DATA/r['domain'];name=f'{r["subject"]}_{r["frame"]:06}_{i:03}';image=folder/'images'/split/f'{name}.jpg';label=folder/'labels'/split/f'{name}.txt';image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,image);lines=[]
  for a,b,c,d in r['products']:lines.append(f'0 {(a+c)/2/r["width"]:.9f} {(b+d)/2/r["height"]:.9f} {(c-a)/r["width"]:.9f} {(d-b)/r["height"]:.9f}')
  label.write_text('\n'.join(lines)+'\n' if lines else '')
  export.append(dict(domain=r['domain'],subject=r['subject'],source=r['source'],frame=r['frame'],crop_xyxy=r.get('crop_xyxy'),split=split,origin=r.get('origin','new_ai_review'),parent_image=r['image_path'],parent_sha256=r['image_sha256'],image=str(image.relative_to(ROOT)),image_sha256=sha(image),label=str(label.relative_to(ROOT)),label_sha256=sha(label),width=r['width'],height=r['height'],products=r['products'],ai_reviewed=True,human_verified=False,session_group=r.get('session_group','MERL_subject_'+r['subject'])))
 for domain in ('merl','phone'):
  (DATA/domain/'fit_only.yaml').write_text(f'path: {DATA/domain}\ntrain: images/train\nval: images/train\nnames:\n  0: handled_product\n')
 stats={}
 for domain,split in [('merl','train'),('merl','reserved_check'),('phone','train')]:
  subset=[r for r in export if r['domain']==domain and r['split']==split];stats[domain+'_'+split]=dict(images=len(subset),new_images=sum(r['origin']=='new_ai_review' for r in subset),products=sum(len(r['products']) for r in subset),negative_images=sum(not r['products'] for r in subset),small_products=sum((c-a)*(d-b)<=1600 for r in subset for a,b,c,d in r['products']),subjects=sorted({r['subject'] for r in subset}))
 manifest=dict(rows=export,excluded_new=excluded,summary=stats,scope='Separate product-only domains. MERL subject-reserved checks not run against any model in this stage. Phone data related development only; no independent check. This export must not be used as joint hand/product supervision. Fit-only YAML aliases training, never reserved checks.')
 (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2));audit()
 frozen={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()};frozen[str(LABEL.relative_to(ROOT))]=sha(LABEL);frozen[str((OUT/'samples.json').relative_to(ROOT))]=sha(OUT/'samples.json')
 (OUT/'reservation.json').write_text(json.dumps(dict(status='reserved_unscored',check_subjects=sorted(check_subjects),input_hashes=frozen,source_hashes={r['source']:r['source_sha256'] for r in rows},prior_merl_training_manifest_sha256=sha(ROOT/'data/retail/merl_fullframe_v2/frames.json'),prior_phone_training_manifest_sha256=sha(ROOT/'data/retail/real_held_products_development_v4/frames.json'),new_model_training_started=False,new_check_predictions_generated=False,default_changed=False,scope='Data-curation stage complete before next fixed training experiment; no new detector accuracy claimed.'),indent=2))
 body='<h1>Detector data expansion</h1><p>Provisional AI product annotations; no human verification. Green: complete product references. Red border: excluded image, not negative. MERL reserved checks remain unscored. Phone images are related development only.</p><pre>'+html.escape(json.dumps(stats,indent=2))+'</pre><p><a href="error_audit.json">Latest error audit</a> · <a href="reservation.json">Frozen check reservation</a> · <a href="../../docs/detector-data-expansion-v1.md">Method</a></p>'
 (OUT/'annotated').mkdir(exist_ok=True)
 for r in rows:
  im=cv2.imread(str(ROOT/r['image_path']));name=Path(r['image_path']).name
  if r['product_complete']:
   for a,b,c,d in r['products']:cv2.rectangle(im,(a,b),(c,d),(40,230,70),2)
  else:cv2.rectangle(im,(2,2),(r['width']-3,r['height']-3),(0,0,255),4)
  cv2.imwrite(str(OUT/'annotated'/name),im);body+=f'<h2>{r["domain"]} {r["subject"]} f{r["frame"]} — {r["split"]}</h2><p>Product complete: {r["product_complete"]}. {html.escape(r["note"])}</p><a href="../../{r["image_path"]}">Raw image</a><br><img loading="lazy" style="max-width:100%" src="annotated/{name}">'
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Detector data expansion</title><style>body{font:16px system-ui;max-width:1050px;margin:24px auto}pre{white-space:pre-wrap}</style>'+body);print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
