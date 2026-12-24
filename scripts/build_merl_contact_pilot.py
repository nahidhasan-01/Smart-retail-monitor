"""Export task-specific pilot labels, annotated gallery, and honest feasibility decision."""
import csv,html,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import cv2,yaml
from run_real_store_videos import ROOT,sha
from merl_contact_data import validate_rows,export_objects
OUT=ROOT/'outputs/merl_contact_pilot_v1'
DATA=ROOT/'data/retail/merl_contact_pilot_v1'
LABEL=ROOT/'scripts/annotations/merl_contact_pilot_v1.json'

def dump(p,x):p.write_text(json.dumps(x,indent=2))

def main():
 if DATA.exists() or (OUT/'report.json').exists():raise ValueError('Refusing to overwrite pilot export')
 annotations=json.loads(LABEL.read_text());rows=annotations['rows'];samples=json.loads((OUT/'samples.json').read_text())
 validate_rows(rows)
 if [(r['source'],r['frame'],r['image_sha256']) for r in rows]!=[(r['source'],r['frame'],r['image_sha256']) for r in samples]:raise ValueError('Review coverage differs from extracted frames')
 DATA.mkdir(parents=True);(OUT/'annotated').mkdir()
 plan=dict(annotation_sha256=sha(LABEL),sample_manifest_sha256=sha(OUT/'samples.json'),validator_sha256=sha(ROOT/'scripts/merl_contact_data.py'),builder_sha256=sha(Path(__file__)),raw_hashes={r['image']:r['image_sha256'] for r in rows},source_hashes={r['source']:r['source_sha256'] for r in rows},training_authorized_condition='Only consider training if visible targets can be labelled reliably. Unknown/occluded contact is never a negative. No contact classifier without confirmed positive contact examples in training and checks.',scope='Annotation feasibility pilot, not model evaluation; no human verified labels or independent evaluation.')
 dump(OUT/'plan.json',plan);counts=Counter();exported=defaultdict(list);cards=[];contact_rows=[]
 for r in rows:
  path=OUT/r['image']
  if sha(path)!=r['image_sha256']:raise ValueError('Raw image changed')
  im=cv2.imread(str(path))
  if im is None or im.shape!=(680,920,3):raise ValueError('Invalid raw image')
  counts['frames']+=1;counts['hand_boxes']+=len(r['hands']);counts['product_boxes']+=len(r['products']);counts['contact_'+r['product_shelf_contact']]+=1;counts['phase_'+r['observed_phase']]+=1
  picture=im.copy()
  for kind,color in [('hands',(255,180,30)),('products',(50,240,80))]:
   for obj in r[kind]:
    a,b,c,d=map(round,obj['box']);cv2.rectangle(picture,(a,b),(c,d),color,2);cv2.putText(picture,obj['id'],(a,max(120,b-4)),0,.45,color,1)
  cv2.rectangle(picture,(0,0),(919,95),(20,20,20),-1)
  for y,text in [(20,f'AI ANNOTATIONS | S{r["subject"]} frame{r["frame"]} | not predictions'),(42,f'Shelf contact: {r["product_shelf_contact"]} | release: NOT OBSERVED'),(64,'Blue: visible hands | green: visible/proposed handled products'),(85,'Hidden hands have no boxes; uncertain product counts excluded from exports')]:cv2.putText(picture,text,(10,y),0,.46,(0,230,255),1)
  name=Path(r['image']).name
  if not cv2.imwrite(str(OUT/'annotated'/name),picture):raise ValueError('Overlay write failed')
  for task in ('hands','products'):
   objs=export_objects(r,task)
   if objs is None:continue
   folder=DATA/task;split='train' if r['split']=='train_pilot' else 'check'
   for sub in ('images','labels'):(folder/sub/split).mkdir(parents=True,exist_ok=True)
   shutil.copy2(path,folder/'images'/split/name)
   lines=[]
   for obj in objs:
    a,b,c,d=obj['box'];lines.append(f'0 {(a+c)/(2*r["width"]):.10f} {(b+d)/(2*r["height"]):.10f} {(c-a)/r["width"]:.10f} {(d-b)/r["height"]:.10f}\n')
   (folder/'labels'/split/Path(name).with_suffix('.txt')).write_text(''.join(lines));exported[task+'_'+split].append(dict(image=name,source=r['source'],frame=r['frame'],boxes=len(objs)))
  contact_rows.append(dict(subject=r['subject'],split=r['split'],frame=r['frame'],state=r['product_shelf_contact'],eligible=r['contact_training_eligible'],visible_release=r['visible_release'],note=r['review_note']))
  cards.append(f'<article data-state="{r["product_shelf_contact"]}"><h2>S{r["subject"]} · frame {r["frame"]} · {r["split"]}</h2><p><strong>Contact: {r["product_shelf_contact"]}</strong> · release not observed</p><img loading="lazy" src="annotated/{name}"><p>{html.escape(r["review_note"])}</p><p>Hand export: {r["hand_annotation_complete"]}; product export: {r["product_annotation_complete"]}. <a href="{r["image"]}">Raw frame</a></p></article>')
 for task in ('hands','products'):
  folder=DATA/task
  for sub in ('images','labels'):
   for split in ('train','check'):(folder/sub/split).mkdir(parents=True,exist_ok=True)
  (folder/'data.yaml').write_text('# PILOT ONLY. Inspect report.json; training is blocked by insufficient labels.\n'+yaml.safe_dump(dict(path=str(folder),train='images/train',val='images/check',names={0:'visible_hand' if task=='hands' else 'handled_product'})))
 dump(DATA/'annotations.json',annotations);dump(DATA/'exports.json',dict(exported))
 with (DATA/'contact_states.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(contact_rows[0]));w.writeheader();w.writerows(contact_rows)
 positives=[r for r in rows if r['product_shelf_contact']=='confirmed_contact']
 decision=dict(status='pilot_complete_training_deferred',train_contact_classifier=False,train_detection_model=False,reason='No directly visible confirmed shelf-contact positives; product training partition has no exhaustive usable frames and hand training partition is too small. Training would not establish the intended contact task.',positive_contact_frames=len(positives),default_changed=False,contact_accuracy=None,independent_evaluation=False,human_verified=False,next_development='Use MERL action intervals for reach/retract temporal development while retaining contact/release as unknown. Expand visible-hand/full-frame product examples on existing development subjects before a detector experiment. Direct contact timing needs a view exposing the shelf interior; this pilot cannot recover hidden contact.')
 dump(OUT/'decision.json',decision)
 report=dict(status='complete',counts=dict(counts),exports={k:dict(images=len(v),boxes=sum(r['boxes'] for r in v)) for k,v in exported.items()},training_started=False,decision=decision,provenance='All 28 selected raw full-frame images individually inspected; approximate AI visible-extent boxes. No interpolation or model-generated pseudo labels.',prior_event_caution=annotations['prior_event_annotation_caution'])
 dump(OUT/'report.json',report)
 # Exact sequential raw-frame verification, not random seeking.
 grouped=defaultdict(dict)
 for r in rows:grouped[r['source']][r['frame']]=r
 for source,wanted in grouped.items():
  if sha(ROOT/source)!=plan['source_hashes'][source]:raise ValueError('Source changed')
  cap=cv2.VideoCapture(str(ROOT/source));f=0
  while f<=max(wanted):
   ok,im=cap.read()
   if not ok:raise ValueError('Early verification decode')
   if f in wanted:
    ok,jpg=cv2.imencode('.jpg',im)
    if not ok or jpg.tobytes()!=(OUT/wanted[f]['image']).read_bytes():raise ValueError('Sample differs from raw decoded frame')
   f+=1
  cap.release()
 for key,records in exported.items():
  task,split=key.rsplit('_',1)
  for record in records:
   r=next(r for r in rows if r['source']==record['source'] and r['frame']==record['frame']);p=DATA/task/'images'/split/record['image']
   if sha(p)!=r['image_sha256']:raise ValueError('Export image mismatch')
   values=[list(map(float,line.split())) for line in (DATA/task/'labels'/split/Path(record['image']).with_suffix('.txt')).read_text().splitlines()]
   expected=[]
   for obj in export_objects(r,task):
    a,b,c,d=obj['box'];expected.append([0,(a+c)/1840,(b+d)/1360,(c-a)/920,(d-b)/680])
   if len(values)!=len(expected) or any(abs(a-b)>1e-9 for v,e in zip(values,expected) for a,b in zip(v,e)):raise ValueError('YOLO label roundtrip differs')
 if sha(LABEL)!=plan['annotation_sha256']:raise ValueError('Annotations changed')
 dump(OUT/'verification.json',dict(status='passed',raw_frames_sequentially_verified=len(rows),subject_overlap=False,unknown_contacts_exported_as_negatives=0,uncertain_detector_frames_exported=0,full_frame_dimensions=[920,680],default_changed=False))
 manifest={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()};dump(OUT/'dataset_hashes.json',manifest)
 (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL hand/product contact annotation pilot</title><style>body{font:16px system-ui;background:#17202b;color:#eee;max-width:1050px;margin:25px auto}img{width:920px;max-width:100%}article{border-top:1px solid #778;padding:20px 0}a{color:#8cd0ff}pre{white-space:pre-wrap}</style><h1>Shelf-contact annotation pilot</h1><p>28 raw MERL frames reviewed across three subjects. These are AI annotations, not detector outputs or human ground truth. Blue boxes: visible hand extents. Green: handled-product extents, including explicitly uncertain proposals excluded from training exports.</p><p><strong>Training deferred: zero directly visible confirmed shelf-contact positives.</strong> Shelf lip hides contact and release. Unknown is never converted into a negative. Detection labels are exported separately by task only when exhaustive enough; this pilot is too small for training.</p><p><a href="report.json">Counts and feasibility</a> · <a href="decision.json">Decision</a> · <a href="verification.json">Verification</a> · <a href="../../scripts/annotations/merl_contact_pilot_v1.json">Annotations</a> · <a href="../../docs/merl-contact-pilot-v1.md">Method and next development</a></p><pre>'+html.escape(json.dumps(report['exports'],indent=2))+'</pre>'+''.join(cards))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
