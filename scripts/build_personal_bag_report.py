"""Publish a local, candid development report for the two frozen bag trials."""
import csv
import html
import json
from pathlib import Path

import cv2

from prepare_personal_bags_v1 import ROOT, sha
from report_real_store_video_run import score

OUT=ROOT/'outputs/personal_bags_v2';DATA=ROOT/'data/retail/personal_bags_v2'


def main():
    report=json.loads((ROOT/'outputs/experiments/personal_bags_v2/report.json').read_text())
    first=json.loads((ROOT/'outputs/experiments/personal_bags_v1/report.json').read_text())
    manifest=json.loads((DATA/'manifest.json').read_text())
    videos=json.loads((OUT/'video_verification.json').read_text())
    for version in ('v1','v2'):
        folder=ROOT/f'outputs/experiments/personal_bags_{version}';plan=json.loads((folder/'plan.json').read_text())
        for path,digest in plan['input_hashes'].items():
            if sha(ROOT/path)!=digest:raise ValueError('Frozen experiment input changed: '+path)
        checkpoint=json.loads((folder/'checkpoint.json').read_text())
        if sha(ROOT/checkpoint['path'])!=checkpoint['sha256']:raise ValueError('Frozen candidate changed')
        with (folder/'training/results.csv').open() as stream:epochs=list(csv.DictReader(stream))
        if len(epochs)!=20:raise ValueError('Trial did not finish all 20 epochs')
    for row in videos:
        if sha(ROOT/row['output'])!=row['sha256'] or row['frames']!=row['decoded_frames']:raise ValueError('Unverified comparison export')
    # Reproduce all image counts directly from stored predictions, rather than trusting presentation totals.
    for model in ['baseline','candidate']:
        for row in report[model]['rows']:
            counts=score([b['xyxy'] for b in row['targets']],[(p['box'],p['confidence']) for p in row['predictions']])
            if counts!=row['counts']:raise ValueError('Stored scores do not reproduce')
    for row in videos:
        capture=cv2.VideoCapture(str(ROOT/row['output']));capture.set(cv2.CAP_PROP_POS_MSEC,3000);ok,image=capture.read();capture.release()
        if not ok:raise ValueError('No comparison poster')
        cv2.imwrite(str(OUT/(row['clip']+'-poster.jpg')),image)
    panels={'Phone crops — training fit':{k:report[k]['summary']['phone_training_fit'] for k in ['baseline','candidate']},
            **{name.replace('_',' '):values for name,values in report['extra_panels'].items()}}
    decision=dict(status='not_promoted',development_gate_passed=report['passes_development_gate'],
                  failed_checks=[k for k,v in report['gate_checks'].items() if not v],
                  independent_accuracy=False,event_accuracy=None,operational_alerts_validated=False,
                  deployed_config_sha256=sha(ROOT/'configs/upload_inference_v2.json'),
                  baseline_weight_sha256=sha(ROOT/'yolo11n.pt'),candidate=report['checkpoint'],
                  phone_training_fit=dict(baseline=report['baseline']['summary']['phone_training_fit'],candidate=report['candidate']['summary']['phone_training_fit']),
                  missed_table_targets=dict(baseline=report['baseline']['recovered_table_targets'],candidate=report['candidate']['recovered_table_targets'],targets=16),
                  panels=panels,videos=videos,dataset=dict(images=len(manifest['rows']),train_images=sum(r['role']=='train' for r in manifest['rows']),
                    regression_images=sum(r['role']=='regression' for r in manifest['rows']),bag_boxes=sum(len(r['boxes']) for r in manifest['rows'])),
                  head_false_box_review=dict(origin='ai_visual_review',human_verified=False,selection='Prediction-led review of frames with multiple bag proposals',
                    clip='IMG_1471',normalized_frames=[387,1212,1215,1218],times_seconds=[16.125,50.5,50.625,50.75],
                    observation='Additional bag boxes cover the bending shopper head, while the real bag remains on the table. These cases were not used for training or acceptance thresholds.'))
    (OUT/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    (DATA/'error_review.json').write_text(json.dumps(decision['head_false_box_review'],indent=2)+'\n')
    queue=DATA/'human_review_queue.csv'
    if not queue.exists():
        with queue.open('w',newline='') as stream:
            fields=['id','source','image','role','annotation_origin','boxes_json','human_verdict','human_reviewer','human_note']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in manifest['rows']:
                writer.writerow({**{k:row[k] for k in ['id','source','image','role','annotation_origin']},'boxes_json':json.dumps(row['boxes']),
                                 'human_verdict':'','human_reviewer':'','human_note':''})
    lines=['# Personal-bag detector development — 2026-11-05','',
           '**Neither candidate was promoted.** Both trials fit the existing phone bag appearances, but fail checks on different images. The private website keeps its existing frozen detector. [Open videos and comparisons](index.html).','',
           '## Completed work','',
           '- Prepared 40 AI-reviewed store crops with 56 bag boxes. The top 150 pixels of resized 960×540 frames are excluded to avoid uncertain background people; labels apply to the resulting 960×390 view.',
           '- Added public COCO bag replay and manually checked basket negatives. The final dataset contains **147 images / 207 bag boxes**, with 100 training images and 47 regression images. All five related phone videos stay in training/development; MERL subjects 10, 13 and 17 supply 12 negative regression frames. Reserved MERL subjects 35–41 were not used.',
           '- Excluded missing public image/label pairs and unlabelled/uncertain bag negatives. A reviewed basket photo was removed because it also shows a personal bag. Original source archives and media remain preserved.',
           '- Completed two fixed 20-epoch trials from YOLO11n, using the final checkpoint only, without threshold or checkpoint sweeps. The corrected trial adds all three bag types and explicit basket negatives. Every label, checkpoint and input is fingerprinted.',
           '- Exported and fully decoded two real comparison videos: 1,110 frames from IMG_1470 and 1,279 from IMG_1471. Person/product/basket boxes are the cached, aligned pipeline output; candidate bag inference is new.','',
           'The 56 phone boxes are repeated views of the same two bag appearances, not 56 different bags. Phone scores measure training fit. Public COCO train/validation images have prior pretrained-model exposure and are development regression rather than independent store-video accuracy. Phone/body annotations exclude remote thin straps; inherited COCO boxes keep their original convention.','',
           '## Measured image diagnostics','',
           '| Panel | Current TP / FP / FN | Candidate TP / FP / FN |','|---|---:|---:|']
    for label,panel in panels.items():
        b,c=panel['baseline'],panel['candidate'];lines.append(f"| {label} | {b['tp']} / {b['fp']} / {b['fn']} | {c['tp']} / {c['fp']} / {c['fn']} |")
    lines+=['','At IoU≥0.5, confidence0.4 and NMS0.7, phone training matches rose from **9/56 to 53/56** and false boxes fell from2 to0. All16 previously missed table-bag targets in IMG_1470/1471 training snapshots were matched. This does not establish performance on an unseen store session.','',
            '**Why the candidate failed:** original public regression false boxes increased1→2; fresh public matches fell6→4 and false boxes increased3→5; the six Test.mp4 negative frames produced3→6 raw false bag boxes. MERL negatives and the four additional basket-negative photos remained at zero false boxes. These are raw bag-branch comparisons before the website’s basket-overlap suppression; they are not false-alert rates.','',
            'The full-video replay also reveals four sampled frames where a bending shopper’s head is boxed as a bag, at16.125s and50.5–50.75s of IMG_1471. [View these errors](additional-bag-proposals.jpg). This prediction-led AI review was not used to tune the threshold or train again.','',
            '## Video scope and event status','',
            '[IMG_1470 side-by-side comparison](IMG_1470-comparison.mp4) · [IMG_1471 side-by-side comparison](IMG_1471-comparison.mp4). Left is the existing COCO bag branch; right is the experimental V2 candidate. Bag boxes are sampled at8Hz and held between samples for display only. The unchanged temporal reviewer receives fresh observations only. Both videos contain related development footage and training moments.','',
            'The replays produced zero qualifying insertion proposals. Visible bag detection is only a prerequisite; these recordings do not establish positive insertion truth. Event precision, recall, false alerts/hour and delay remain unmeasured. No live alarm or operational concealment claim was added.','',
            '## Next evidence required','',
            'Obtain separate store recording sessions with varied bag types, worn/carried/static bags, head/hand confusion cases, shoppers crossing, empty-hand bag contact and normal basket handling. Review visible bag bodies independently in full frames. Record clearly visible bag/pocket insertions as well as normal shelf and basket actions for the event stage; mark occluded outcomes uncertain. Keep related sessions together.','',
            'The [human review queue](../../data/retail/personal_bags_v2/human_review_queue.csv) has blank human decisions. AI labels do not count as independent human verification. An [intake template](../../data/retail/personal_bags_v2/new_session_template.csv) is prepared for actual new recordings; it contains no fabricated observations.','',
            '## Sources and reproduction','',
            'The [Ultralytics COCO128 documentation](https://docs.ultralytics.com/datasets/detect/coco128/) describes its COCO train2017 sample and class mapping. Additional source labels come from the official [Ultralytics COCO dataset configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml); 48 selected images were downloaded from the original COCO image bucket. [COCO terms](https://cocodataset.org/#termsofuse) and download provenance are retained locally. Existing user-supplied basket images remain in their original dataset. No new external images were published to the website.','',
            '[V1 frozen plan](../experiments/personal_bags_v1/plan.json) · [V1 full results](../experiments/personal_bags_v1/report.json) · [V2 frozen plan](../experiments/personal_bags_v2/plan.json) · [V2 full results](../experiments/personal_bags_v2/report.json) · [Annotation manifest](../../data/retail/personal_bags_v2/manifest.json) · [Decision](decision.json) · [Video verification](video_verification.json).','',
            '```bash','.venv/bin/python scripts/train_personal_bags_v1.py','.venv/bin/python scripts/train_personal_bags_v2.py',
            '.venv/bin/python scripts/render_personal_bag_comparison.py','.venv/bin/python scripts/build_personal_bag_report.py',
            '.venv/bin/python -m unittest discover -s tests','```','',
            'Training and rendering refuse to overwrite an existing trial. Existing frozen datasets are sufficient for reproduction in a separate workspace. Final checkpoints are evaluated even though Ultralytics also writes a best checkpoint and prints fit-only metrics; those metrics are not independent validation.']
    (OUT/'results.md').write_text('\n'.join(lines)+'\n')
    table=''.join('<tr><th>'+html.escape(name)+'</th>'+''.join(f"<td>{p[k]['tp']} / {p[k]['fp']} / {p[k]['fn']}</td>" for k in ['baseline','candidate'])+'</tr>' for name,p in panels.items())
    failures=''.join('<li>'+html.escape(name.replace('_',' '))+'</li>' for name in decision['failed_checks'])
    gallery=[]
    for row in manifest['rows']:
        label=row['id']+' · '+('TRAINING FIT' if row['role']=='train' else 'DEVELOPMENT REGRESSION')
        gallery.append('<article data-role="'+row['role']+'"><h3>'+html.escape(label)+'</h3><div class="pair"><figure><img loading="lazy" src="baseline/'+row['id']+'.jpg" alt="Current detector '+row['id']+'"><figcaption>Current detector</figcaption></figure><figure><img loading="lazy" src="candidate/'+row['id']+'.jpg" alt="Candidate '+row['id']+'"><figcaption>Candidate</figcaption></figure></div></article>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sigmoix · Bag detector development</title><style>
:root{color-scheme:dark;background:#11160f;color:#e5eddf;font-family:system-ui}*{box-sizing:border-box}body{max-width:1300px;margin:auto;padding:28px}h1{font-size:clamp(29px,4vw,48px);margin:14px 0}p,li{line-height:1.6}.eyebrow{color:#c4fa7c;letter-spacing:2px;font-size:12px}.notice{background:#30291b;border-left:4px solid #e9be69;padding:18px}.stats{display:flex;gap:16px;flex-wrap:wrap;margin:24px 0}.stats div{flex:1;min-width:150px;background:#20291b;padding:18px}.stats strong{display:block;font-size:29px}button,select{font:inherit;padding:10px;background:#293421;color:#ecf7e3;border:1px solid #698252;border-radius:5px;cursor:pointer}button[aria-pressed=true],button:hover{background:#c4fa7c;color:#172110}a{color:#c4fa7c}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}video{display:block;width:100%;background:black}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;min-width:570px}th,td{text-align:left;padding:13px;border-bottom:1px solid #435237}details{background:#1c2418;padding:18px;margin:24px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0}img{width:100%;height:auto}figcaption{font-size:13px;color:#bfceb4}article{border-top:1px solid #435237;padding:15px 0}article[hidden]{display:none}.muted{color:#bac8b1}footer{padding:30px 0;line-height:1.8}.error{color:#ffd485}@media(max-width:650px){body{padding:16px}.pair{grid-template-columns:1fr}.stats div{min-width:120px;padding:14px}.stats strong{font-size:24px}}
</style><body><header><div class="eyebrow">SIGMOIX AI · 05 NOV 2026 · DEVELOPMENT ONLY</div><h1>Better on the familiar bag.<br>Still fails the wider checks.</h1><p class="notice"><strong>Candidate not deployed.</strong> Two training trials recover the missed table-bag examples but introduce other errors. The existing website detector is preserved. Independent bag and insertion-event accuracy remain unmeasured.</p></header>
<div class="stats"><div><strong>147</strong>labelled development images</div><div><strong>207</strong>bag boxes</div><div><strong>16 / 16</strong>missed table targets recovered<br><small>training snapshots only</small></div><div><strong>2</strong>fixed training trials</div></div>
<section><h2>Watch the actual comparison</h2><div class="controls"><button id="clip-1470" aria-pressed="true">IMG_1470</button><button id="clip-1471" aria-pressed="false">IMG_1471</button><a id="download" href="IMG_1470-comparison.mp4" download>Download comparison</a></div><video id="video" controls playsinline preload="metadata" poster="IMG_1470-poster.jpg" src="IMG_1470-comparison.mp4"></video><p id="media-status" class="error" role="status"></p><p class="muted">Left: existing COCO bag detector. Right: V2 candidate. Related development footage includes training moments. Bag boxes run at8Hz and are held for display only. Other detection layers are unchanged cached inference. This video measures no independent accuracy.</p></section>
<section><h2>What changed in the checks</h2><p>Entries show matched boxes / false boxes / missed reference boxes. Mint boxes are references; blue boxes are predictions. The phone reference labels are AI-reviewed. Public annotations retain their original conventions and prior pretrained-model exposure.</p><div class="scroll"><table><thead><tr><th>Panel and scope</th><th>Current</th><th>Candidate</th></tr></thead><tbody>'''+table+'''</tbody></table></div><p>The familiar phone crops improve from9/56 to53/56 matched targets. The 56 boxes mostly repeat the same two bag appearances. They measure training fit. Fresh public matches fall6→4, and Test.mp4 raw false bag boxes increase3→6.</p></section>
<section><h2>Errors remain visible</h2><p>The candidate also boxes the bending shopper’s head as a bag in four sampled observations. These prediction-led error cases were recorded after training and were not used to alter thresholds.</p><img loading="lazy" src="additional-bag-proposals.jpg" alt="Four candidate bag boxes incorrectly cover the shopper head"><details><summary>Failed acceptance checks</summary><ul>'''+failures+'''</ul></details></section>
<section><h2>Review the image comparisons</h2><p>All147 images are available. Choose a subset; training images cannot establish independent performance.</p><label>Show <select id="filter"><option value="regression">Development regression</option><option value="train">Training fit</option><option value="all">All images</option></select></label><div id="gallery">'''+''.join(gallery)+'''</div></section>
<section><h2>Evidence still needed</h2><p>New store sessions need varied bag types, head/hand negatives and normal basket handling, reviewed independently in full frames. Clearly visible positive bag/pocket insertions are still missing. Both video replays produced zero qualifying insertion proposals; event accuracy and alert delay stay unmeasured.</p></section>
<footer><a href="results.md">Full report</a> · <a href="decision.json">Deployment decision</a> · <a href="video_verification.json">Video verification</a> · <a href="../../data/retail/personal_bags_v2/human_review_queue.csv">Human review queue</a><br><span class="muted">No production model, website source or operational alarm was changed.</span></footer><script>
const video=document.querySelector('#video');for(const id of ['1470','1471'])document.querySelector('#clip-'+id).addEventListener('click',()=>{video.pause();video.src='IMG_'+id+'-comparison.mp4';video.poster='IMG_'+id+'-poster.jpg';document.querySelector('#download').href=video.getAttribute('src');document.querySelector('#media-status').textContent='';for(const other of ['1470','1471'])document.querySelector('#clip-'+other).setAttribute('aria-pressed',String(id===other));video.load()});video.addEventListener('error',()=>{document.querySelector('#media-status').textContent='Comparison video could not load. Keep the HTML page with its recording files.'});const filter=document.querySelector('#filter');function applyFilter(){for(const row of document.querySelectorAll('#gallery article'))row.hidden=filter.value!=='all'&&row.dataset.role!==filter.value}filter.addEventListener('change',applyFilter);applyFilter();
</script></body></html>'''
    (OUT/'index.html').write_text(page)
    intake=DATA/'new_session_template.csv'
    if not intake.exists():
        intake.write_text('session_id,source_file,recording_group,bag_types,scenario,independent_reviewer,status\n,,,,,,pending_actual_recording\n')
    print('Built review report; candidates not promoted. Images:',len(manifest['rows']))


if __name__=='__main__':main()
