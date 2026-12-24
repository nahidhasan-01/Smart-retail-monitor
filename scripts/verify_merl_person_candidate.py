"""Audit full overhead-person/association outputs and write a reviewable result."""
import csv,json,re
from pathlib import Path
from run_real_store_videos import ROOT,sha
from verify_merl_review import audit
OUT=ROOT/'outputs/merl_person_association_v2'

def main():
 report=json.loads((OUT/'report.json').read_text());plan=json.loads((OUT/'plan.json').read_text());summaries=json.loads((OUT/'detections/summary.json').read_text())['summaries'];training=ROOT/'outputs/experiments/merl_people_v1';frozen=json.loads((training/'plan.json').read_text())
 if report['frames']!=12050 or report['verified_output_frames']!=12050:raise ValueError('Incomplete full run')
 if sha(ROOT/plan['candidate'])!=plan['candidate_sha256'] or sha(ROOT/'yolo11n.pt')!=frozen['baseline_sha256']:raise ValueError('Model checksum changed')
 epochs=list(csv.DictReader(open(training/'training/results.csv')))
 if len(epochs)!=30:raise ValueError('Fixed training budget incomplete')
 for filename,digest in frozen['input_hashes'].items():
  if sha(ROOT/filename)!=digest:raise ValueError('Frozen training input changed')
 for filename,digest in plan['source_hashes'].items():
  if sha(ROOT/filename)!=digest:raise ValueError('Video changed')
 for stem,digest in plan['product_input_hashes'].items():
  if sha(ROOT/'outputs/merl_association_v1/normalized_input'/stem/'detections.csv')!=digest:raise ValueError('Baseline input changed')
 structural=audit(OUT/'detections',OUT/'associations',summaries)
 if structural['product_observation_rows']!=6738:raise ValueError('Product coverage changed')
 # Reconfirm product value equality independently of the generator.
 for s in summaries:
  stem=Path(s['source']).stem
  def products(path):
   return [(int(r['frame']),r['track_id'],float(r['confidence']),*[float(r[k]) for k in ['x1','y1','x2','y2']]) for r in csv.DictReader(open(path)) if r['class']=='held_product']
  if products(OUT/'detections'/stem/'detections.csv')!=products(ROOT/'outputs/merl_association_v1/normalized_input'/stem/'detections.csv'):raise ValueError('Product observations differ')
 for filename in [OUT/'index.html',training/'index.html',ROOT/'outputs/experiments/merl_people_v1_nms045/index.html',ROOT/'outputs/merl_person_review_v1/index.html']:
  for target in re.findall(r'(?:href|src)="([^"]+)"',filename.read_text()):
   if not target.startswith(('https:','http:','#')) and not (filename.parent/target).exists():raise ValueError('Missing gallery link: '+target)
 result=dict(status='passed',frames=12050,product_observations_unchanged=6738,training_epochs=30,association_structure=structural,source_and_frozen_input_hashes_unchanged=True,default_changed=False,human_verified=False,independent_evaluation=False)
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));follow=json.loads((ROOT/'outputs/experiments/merl_people_v1_nms045/report.json').read_text());decision=dict(candidate=plan['candidate'],candidate_sha256=plan['candidate_sha256'],person_nms_iou=.45,original_nms07_experiment_passed=False,post_diagnosis_development_followup_passed=follow['passes_development_gate'],full_run_check_counts=report['actual_full_run_check_counts'],default_changed=False,independent_evaluation=False,human_verified=False,reason='Keep as explicit MERL development candidate. Small AI-reviewed subject-separated sample and post-diagnosis NMS adjustment do not establish generalization or association accuracy.')
 (OUT/'decision.json').write_text(json.dumps(decision,indent=2));lines=['# MERL overhead-person candidate result','','A separate person detector was fine-tuned on 20 AI-reviewed images from subjects10/14/20/26 and checked on 15 labeled people from32/33/34. No check-subject takes entered this training set. The original experiment at NMS0.7 improved matches11→14 but introduced three duplicate boxes, so it failed its gate.','','A separately reported, post-diagnosis NMS0.45 adjustment compared both models at the same settings: **11/15→14/15 matches, zero false boxes for both**. Both detected nothing in one supplemental reviewed empty scene. This is development tuning, not independent validation. One clipped-person miss remains. Crouching/crowded coverage is unestablished.','','## Full-video run','', 'All three MERL videos (12,050 frames) were processed and all detector/association output frames re-decoded. All 6,738 MERL V5 product observations retained exactly the same frame, boxes, confidence and IDs. Only person weights/tracking and the NMS setting changed.','', 'Actual tracked detections at the 15 labeled moments:','', '```json',json.dumps(report['actual_full_run_check_counts'],indent=2),'```','','## Association output counts','','| Video | Baseline linked rows | Candidate linked rows |','|---|---:|---:|']
 for before,after in zip(report['baseline_videos'],report['videos']):lines.append(f"| {after['video']} | {before['status_counts'].get('linked',0)} | {after['status_counts'].get('linked',0)} |")
 lines+=['','These are detection-frame row counts, not unique products or verified association accuracy. More links are not proof of more correct links. Current-person presence and temporal confirmation checks passed; identity correctness and hand contact require labels. No placement recognition is implemented.','','The original detector and model defaults remain unchanged; the new candidate is used explicitly in this versioned run. All source/data hashes passed verification. Thirty fixed training epochs completed and 51 unit tests passed.','','- [Videos and screenshots](index.html)','- [Person labels](../merl_person_review_v1/index.html)','- [Original failed comparison](../experiments/merl_people_v1/index.html)','- [NMS follow-up comparison](../experiments/merl_people_v1_nms045/index.html)','- [Structural verification](verification.json)']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n');page=OUT/'index.html';text=page.read_text().replace('<h1>Overhead-person candidate + unchanged MERL products</h1>','<h1>Overhead-person candidate + unchanged MERL products</h1><p><a href="report.md">Results and limits</a> · <a href="verification.json">Verification</a></p>');page.write_text(text);print(json.dumps(result,indent=2));print('Actual full run checks',report['actual_full_run_check_counts'])
if __name__=='__main__':main()
