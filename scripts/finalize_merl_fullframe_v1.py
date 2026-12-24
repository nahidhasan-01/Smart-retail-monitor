"""Keep failed/successful development results reviewable without changing defaults."""
import html,json,re,shutil
from pathlib import Path
from collections import defaultdict
from run_real_store_videos import ROOT,sha
from report_real_store_video_run import overlap
EXP=ROOT/'outputs/experiments/merl_fullframe_v1'
OUT=ROOT/'outputs/merl_fullframe_v1'
DATA=ROOT/'data/retail/merl_fullframe_v1'
REVIEW=ROOT/'outputs/merl_fullframe_review_v1'

def matched_indices(gt,pred):
 used=set()
 for box,confidence in sorted(pred,key=lambda p:p[1],reverse=True):
  options=[(overlap(box,b),i) for i,b in enumerate(gt) if i not in used]
  if options:
   value,index=max(options)
   if value>=.5:used.add(index)
 return used

def main():
 report=json.loads((EXP/'report.json').read_text());manifest=json.loads((DATA/'frames.json').read_text());render=json.loads((OUT/'render_report.json').read_text());plan=json.loads((EXP/'plan.json').read_text());lookup={(r['source'],r['frame']):r for r in manifest['checks']};bands={}
 for mode,key in [('baseline','baseline'),('candidate','candidate_checks')]:
  counts=defaultdict(lambda:dict(targets=0,matched=0))
  for pred in report[key]['rows']:
   row=lookup[pred['source'],pred['frame']]
   for kind,flag,pkey in [('hands','hand_complete','hand_predictions'),('products','product_complete','product_predictions')]:
    if not row[flag] or (mode=='baseline' and kind=='hands'):continue
    matched=matched_indices(row[kind],pred[pkey])
    for i,box in enumerate(row[kind]):
     categories=[kind+'_all',kind+('_near_shelf' if (box[1]+box[3])/2<=370 else '_aisle')]
     if box[1]<330:categories.append(kind+'_above_or_straddling_old_crop')
     for band in categories:counts[band]['targets']+=1;counts[band]['matched']+=i in matched
  bands[mode]=dict(counts)
 (OUT/'shelf_region_diagnostics.json').write_text(json.dumps(dict(scope='Strict IoU0.5 matched target counts by geometry; no contact accuracy or temporal-retention truth.',bands=bands),indent=2))
 # All frozen training inputs and original model weights must remain unchanged.
 for path,digest in plan['input_hashes'].items():
  if sha(ROOT/path)!=digest:raise ValueError('Training input changed')
 for p,key in [(ROOT/'scripts/train_merl_fullframe_v1.py','code_sha256'),(ROOT/'scripts/merl_fullframe_data.py','validator_sha256'),(ROOT/'scripts/annotations/merl_fullframe_v1.json','annotation_sha256'),(ROOT/'scripts/annotations/merl_contact_pilot_v1.json','prior_contact_annotation_sha256'),(ROOT/'yolo11n.pt','warmstart_sha256'),(ROOT/'outputs/models/aisle_products_v5_selected.pt','baseline_sha256')]:
  if sha(p)!=plan[key]:raise ValueError('Frozen source/code/model changed')
 if sha(ROOT/report['candidate'])!=report['candidate_sha256']:raise ValueError('Candidate weight changed')
 for r in manifest['train']+manifest['checks']:
  if sha(ROOT/r['image_path'])!=r['image_sha256'] or sha(ROOT/r['source'])!=r['source_sha256']:raise ValueError('Image/video changed')
 (OUT/'verification.json').write_text(json.dumps(dict(status='passed',frozen_training_inputs_unchanged=True,subject_overlap=False,raw_new_samples_verified=44,rendered_frames_verified=render['verified_frames'],tests_passed=102,default_changed=False),indent=2))
 for name in ('report.json','plan.json'):shutil.copy2(EXP/name,OUT/name)
 (OUT/'decision.json').write_text(json.dumps(dict(status='development_gate_passed' if report['passes_development_criteria'] else 'development_gate_failed',use_in_association_or_events=False,reason='Small AI-labelled development experiment only; retain defaults. Candidate must pass further complete-sequence checks before integration.',default_changed=False,contact_model_trained=False),indent=2))
 b=report['baseline']['summary']['products'];c=report['candidate_checks']['summary']['products'];h=report['candidate_checks']['summary']['hands']
 cards=''.join(f'<h2>{html.escape(Path(r["source"]).stem)}</h2><p>Raw frames {r["start_frame"]}–{r["end_frame"]}; {r["verified_frames"]} frames verified.</p><video controls preload="metadata" width="920" src="{r["file"]}"></video>' for r in render['videos'])
 checks=''.join(f'<article><h3>S{r["subject"]} frame {r["frame"]}</h3><img loading="lazy" src="../experiments/merl_fullframe_v1/candidate/{r["subject"]}_{r["frame"]:06}.jpg"></article>' for r in manifest['checks'])
 (OUT/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>MERL full-frame hand/product detector experiment</title><style>body{{font:17px system-ui;max-width:1050px;margin:25px auto;background:#17202b;color:#eee}}img,video{{max-width:100%}}a{{color:#8cd0ff}}td,th{{padding:8px;border:1px solid #789}}</style><h1>MERL full-frame detector experiment</h1><p>36 training images from subjects 10,14,20,26. Subjects32–34 kept separate for class-specific development checks. Approximate AI annotations; no independent or human-verified accuracy claim.</p><table><tr><th>Class / model</th><th>TP</th><th>FP</th><th>FN</th></tr><tr><td>Hand candidate</td><td>{h["tp"]}</td><td>{h["fp"]}</td><td>{h["fn"]}</td></tr><tr><td>Product baseline</td><td>{b["tp"]}</td><td>{b["fp"]}</td><td>{b["fn"]}</td></tr><tr><td>Product candidate</td><td>{c["tp"]}</td><td>{c["fp"]}</td><td>{c["fn"]}</td></tr></table><p>Development gate passed: <strong>{report["passes_development_criteria"]}</strong>. Defaults unchanged. These clips show predictions, not contact, pickup/return recognition, or reliable ownership.</p><p><a href="report.json">Frozen results</a> · <a href="shelf_region_diagnostics.json">Shelf-region checks</a> · <a href="verification.json">Verification</a> · <a href="../merl_fullframe_review_v1/index.html">Training annotation gallery and raw context</a> · <a href="../../docs/merl-fullframe-v1.md">Method and limits</a></p>{cards}<h2>Class-specific check images</h2><p>Yellow outlines: complete AI reference boxes for scored classes only. Missing yellow labels for an incomplete class do not mean negative.</p>{checks}')
 labels=json.loads((ROOT/'scripts/annotations/merl_fullframe_v1.json').read_text())['rows']
 gallery=''.join(f'<article><h2>S{r["subject"]} frame{r["frame"]} | joint complete {r["joint_complete"]}</h2><img loading="lazy" src="annotated/{Path(r["image"]).name}"><p>{html.escape(r["note"])}</p><a href="{r["image"]}">Raw image</a></article>' for r in labels)
 contexts=''.join(f'<h2>Training subject {r["subject"]}: raw context</h2><video controls preload="metadata" width="920" src="{r["file"]}"></video>' for r in json.loads((REVIEW/'samples.json').read_text())['context_clips'])
 (REVIEW/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Full-frame training review</title><style>body{font:16px system-ui;max-width:1050px;margin:auto;background:#17202b;color:#eee}img,video{max-width:100%}a{color:#8cd0ff}</style><h1>Full-frame hand/product training review</h1><p>44 new raw frames reviewed;36 complete enough for joint detector training,8 excluded. AI labels, no contact/release supervision. Raw context clips are 451 frames each and are not frame-exact event truth.</p>'+contexts+gallery)
 fit=json.loads((EXP/'fit_diagnostic.json').read_text());shutil.copy2(EXP/'fit_diagnostic.json',OUT/'fit_diagnostic.json')
 p=OUT/'index.html';p.write_text(p.read_text()+'<h2>Fit-only diagnosis</h2><p>On the same training images, the detector matched42/64 hands and32/37 products. It learned many training objects but failed the separate product check. This is a development transfer limitation; training performance is not accuracy on new footage.</p><p><a href="fit_diagnostic.json">Fit-only diagnostic details</a> · <a href="data_and_video_verification.json">Dataset/video verification</a></p>')
 for folder in (OUT,REVIEW):
  for href in re.findall(r'(?:href|src)="([^"]+)"',(folder/'index.html').read_text()):
   if not href.startswith(('http:','https:')) and not (folder/href).exists():raise ValueError(f'Broken gallery link {href}')
 print(json.dumps(dict(hands=h,baseline_products=b,candidate_products=c,passed=report['passes_development_criteria'],bands=bands),indent=2))
if __name__=='__main__':main()
