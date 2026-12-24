"""Summarize frozen v2 data/check results and publish local diagnostic galleries."""
import html,json,re,shutil
from pathlib import Path
from collections import defaultdict
from run_real_store_videos import ROOT,sha
from finalize_merl_fullframe_v1 import matched_indices
EXP=ROOT/'outputs/experiments/merl_fullframe_v2';OUT=ROOT/'outputs/merl_fullframe_v2';REVIEW=ROOT/'outputs/merl_fullframe_review_v2';DATA=ROOT/'data/retail/merl_fullframe_v2'

def main():
 report=json.loads((EXP/'report.json').read_text());render=json.loads((OUT/'render_report.json').read_text());manifest=json.loads((DATA/'frames.json').read_text());lookup={(r['source'],r['frame']):r for r in manifest['checks']};bands={}
 for mode in ('baseline','candidate'):
  counts=defaultdict(lambda:dict(targets=0,matched=0))
  for pred in report[mode]['rows']:
   r=lookup[pred['source'],pred['frame']]
   for kind,flag in [('hands','hand_complete'),('products','product_complete')]:
    if not r[flag]:continue
    matched=matched_indices(r[kind],pred['predictions'][kind])
    for i,box in enumerate(r[kind]):
     a,b,c,d=box;categories=[kind+'_all',kind+('_near_shelf' if (b+d)/2<=370 else '_aisle')]
     if (c-a)*(d-b)<=1600:categories.append(kind+'_small_area_le1600px2')
     if b<330:categories.append(kind+'_above_or_straddling_old_crop')
     for band in categories:counts[band]['targets']+=1;counts[band]['matched']+=i in matched
  bands[mode]=dict(counts)
 (OUT/'region_diagnostics.json').write_text(json.dumps(dict(scope='Strict IoU0.5 matched target counts, correlated frames and provisional AI boxes. Geometric bands do not establish physical shelf contact or action outcomes.',bands=bands),indent=2))
 for file in ['report.json','plan.json']:shutil.copy2(EXP/file,OUT/file)
 b=report['baseline']['summary'];c=report['candidate']['summary'];table=''
 for kind in ('hands','products'):
  for mode,stats in [('V1 experiment',b[kind]),('V2 experiment',c[kind])]:table+=f'<tr><td>{kind}</td><td>{mode}</td><td>{stats["tp"]}</td><td>{stats["fp"]}</td><td>{stats["fn"]}</td><td>{stats["precision"]:.1%}</td><td>{stats["recall"]:.1%}</td></tr>'
 clips=''.join(f'<h2>Subject {r["subject"]}</h2><p>Raw frames {r["start_frame"]}–{r["end_frame"]}. Left: V1 experiment; right: V2 experiment. {r["verified_frames"]} frames decoded.</p><video controls preload="metadata" width="1050" src="{r["file"]}"></video><p><a href="{r["subject"]}_detections.csv">Both models’ raw detections</a></p>' for r in render['videos'])
 checks=''.join(f'<article><h2>S{r["subject"]} frame {r["frame"]}</h2><img loading="lazy" src="../experiments/merl_fullframe_v2/baseline/{r["subject"]}_{r["frame"]:06}.jpg"><img loading="lazy" src="../experiments/merl_fullframe_v2/candidate/{r["subject"]}_{r["frame"]:06}.jpg"></article>' for r in manifest['checks'])
 (OUT/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>MERL expanded hand/product detector comparison</title><style>body{{font:17px system-ui;background:#17202b;color:#eee;max-width:1100px;margin:25px auto}}video{{max-width:100%}}img{{width:49%;max-width:100%}}a{{color:#8cd0ff}}td,th{{padding:8px;border:1px solid #789}}</style><h1>Expanded MERL detector experiment</h1><p>61 training frames from10 subjects;33 new check frames from subjects27–29. AI labels and small correlated sequences, not independent human-verified accuracy. Yellow references are drawn only for complete/scored classes.</p><table><tr><th>Class</th><th>Model</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr>{table}</table><p>Frozen development gate passed: <strong>{report["passes_development_gate"]}</strong>. Original models/defaults unchanged. Neither model infers physical contact, release, ownership or actions.</p><p><a href="report.json">Full results</a> · <a href="region_diagnostics.json">Near-shelf/small-target checks</a> · <a href="verification.json">Verification</a> · <a href="../merl_fullframe_review_v2/index.html">Annotation audit and new labels</a> · <a href="../../docs/merl-fullframe-v2.md">Method and limitations</a></p>{clips}<h2>All new check images: V1 left, V2 right</h2><p>Incomplete classes are excluded, not counted as negative. Empty or clipped/occluded images remain visible here even if neither class is scored.</p>{checks}')
 annotations=json.loads((ROOT/'scripts/annotations/merl_fullframe_v2.json').read_text());gallery=''.join(f'<article><h2>S{r["subject"]} frame{r["frame"]} · {r["split"]}</h2><img loading="lazy" src="annotated/{Path(r["image"]).name}"><p>{html.escape(r["note"])}</p><p>Hands complete: {r["hand_complete"]}; products complete: {r["product_complete"]}. <a href="{r["image"]}">Raw</a></p></article>' for r in annotations['rows'])
 (REVIEW/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MERL annotation expansion and audit</title><style>body{font:17px system-ui;background:#17202b;color:#eee;max-width:1050px;margin:auto}img{max-width:100%}a{color:#8cd0ff}article{border-top:1px solid #789;padding:20px}</style><h1>MERL annotation expansion and audit</h1><p>75 new raw frames manually inspected by the AI reviewer, 28 new joint-complete training images. Three ambiguous older training frames excluded from V2. Old labels/results preserved. No human review or inferred occluded boxes.</p><p><a href="../../scripts/annotations/merl_fullframe_v2_audit.json">Prior error/label audit</a> · <a href="../../scripts/annotations/merl_fullframe_v2.json">New annotations</a> · <a href="data_verification.json">Data verification</a></p>'+gallery)
 decision=dict(status='development_gate_passed' if report['passes_development_gate'] else 'development_gate_failed',integrated_into_tracking_or_events=False,default_changed=False,human_verified=False,independent_evaluation=False,reason='Preserved development candidate only; contact/ownership/temporal accuracy has not been evaluated.')
 (OUT/'decision.json').write_text(json.dumps(decision,indent=2))
 for folder in (OUT,REVIEW):
  for href in re.findall(r'(?:href|src)="([^"]+)"',(folder/'index.html').read_text()):
   if not href.startswith(('http:','https:')) and not (folder/href).exists():raise ValueError(f'Broken gallery link {href}')
 print(json.dumps(dict(baseline=b,candidate=c,passed=report['passes_development_gate'],bands=bands),indent=2))
if __name__=='__main__':main()
