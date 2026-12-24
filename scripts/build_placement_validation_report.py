"""Build a source-linked development audit without turning AI notes into accuracy."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from evaluate_placement_review import evaluate

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_ai_cases(reference, runs):
    if (reference.get('annotation_origin') != 'ai_visual_review'
            or reference.get('human_reviewed') is not False
            or reference.get('independently_reviewed') is not False
            or reference.get('complete_recording_reviewed') is not False):
        raise ValueError('This report accepts only explicitly incomplete AI observations')
    clips = {Path(r['source']).stem: r for r in runs}
    ids = set()
    for case in reference['cases']:
        clip = clips.get(case['clip'])
        if clip is None or case['id'] in ids:
            raise ValueError('Unknown recording or duplicate case')
        ids.add(case['id'])
        start, end = case['start_seconds'], case['end_seconds']
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (start, end)):
            raise ValueError('Invalid case interval')
        if not 0 <= start < end <= clip['duration_seconds']:
            raise ValueError('Case is outside its recording')
        if case.get('eligible_as_human_ground_truth') is not False or case.get('insertion_truth') != 'not_established':
            raise ValueError('AI cases cannot establish insertion ground truth')
    return clips


def collect(folder, reference_path):
    freeze, runs, reference = read(folder / 'freeze.json'), read(folder / 'runs.json'), read(reference_path)
    expected = reference_path.with_suffix('.sha256').read_text().split()[0]
    if sha(reference_path) != expected:
        raise ValueError('Frozen AI observations changed')
    if len(runs) != len(freeze['sources']):
        raise ValueError('The audit has unfinished recordings')
    validate_ai_cases(reference, runs)
    registered = {r['source']: r for r in freeze['sources']}
    records, gates = [], []
    for run in runs:
        name = Path(run['source']).stem
        original = (ROOT / run['source']).resolve()
        original.relative_to((ROOT / 'data/raw').resolve())
        source = registered[run['source']]
        summary, prediction = read(folder / name / 'summary.json'), read(folder / name / 'events.json')
        if sha(original) != source['sha256'] or summary['source_sha256'] != source['sha256']:
            raise ValueError('Original recording fingerprint differs')
        if summary['model_signature'] != freeze['model_signature'] or run['model_signature'] != freeze['model_signature']:
            raise ValueError('Frozen models or settings differ')
        if summary['event_policy_sha256'] != freeze['policy_sha256']:
            raise ValueError('Frozen event policy differs')
        for artifact, field in [('source.mp4', 'normalized_sha256'), ('annotated.mp4', 'annotated_sha256'),
                                ('detections.json', 'detections_sha256'), ('events.json', 'events_sha256')]:
            if sha(folder / name / artifact) != summary[field]:
                raise ValueError('Result artifact fingerprint differs: ' + name + '/' + artifact)
        if (prediction['source_sha256'] != summary['source_sha256']
                or prediction['model_signature'] != summary['model_signature']
                or summary['video']['frames'] != run['frames']
                or summary['runner_sha256'] != run['runner_sha256']):
            raise ValueError('Result provenance differs')
        if run['split'] != 'development_only' or run['independent_accuracy'] is not False:
            raise ValueError('These consumed recordings cannot be declared an independent holdout')
        # Exercise the existing evaluator's guard with the actual AI provenance.
        reference_for_clip = dict(reference, source_sha256=summary['source_sha256'],
                                  duration_seconds=run['duration_seconds'])
        gate = evaluate(prediction, reference_for_clip)
        if gate['ready'] or gate['metrics'] is not None:
            raise ValueError('AI observations were incorrectly accepted as human truth')
        gates.append(dict(clip=name, **gate))
        assessment = prediction['assessment']
        records.append(dict(clip=name, **run, counts=summary['counts'],
                            bag_proposals=assessment['bag_candidates'],
                            pocket_region_proposals=assessment['uncertain_pocket_candidates'],
                            events=prediction['events'], diagnostics=assessment['diagnostics'],
                            basket_conflicts_suppressed=assessment['bag_basket_conflicts_suppressed'],
                            ai_cases=sum(c['clip'] == name for c in reference['cases']),
                            artifacts={k: summary[k] for k in ('normalized_sha256', 'annotated_sha256',
                                                               'detections_sha256', 'events_sha256')}))
    production = None
    production_path = folder / 'production_export_regression/verification.json'
    if production_path.exists():
        verified = read(production_path)
        result = verified['result']
        target = next(r for r in records if r['clip'] == 'IMG_1470')
        if (verified['source_sha256'] != target['source_sha256']
                or verified['decoded_frames'] != target['frames']
                or result['model_signature'] != freeze['model_signature']
                or result['runner_sha256'] != freeze['runner_sha256']
                or not verified['actual_inference'] or not verified['range_download_verified']):
            raise ValueError('Hosted export repair was not verified against these frozen inputs')
        production = dict(path='production_export_regression/verification.json',
                          sha256=sha(production_path), decoded_frames=verified['decoded_frames'],
                          job_id=verified['job_id'], actual_inference=True,
                          independent_accuracy=False)
    return dict(schema_version=1, audit_type='development_only_sampled_ai_review',
                model_signature=freeze['model_signature'], policy_sha256=freeze['policy_sha256'],
                reference_path=str(reference_path.relative_to(ROOT)), reference_sha256=sha(reference_path),
                recordings=records, production_export_verification=production,
                total_frames=sum(r['frames'] for r in records),
                total_seconds=sum(r['duration_seconds'] for r in records),
                bag_proposals=sum(r['bag_proposals'] for r in records),
                pocket_region_proposals=sum(r['pocket_region_proposals'] for r in records),
                ai_case_counts=dict(Counter(c['observation'] for c in reference['cases'])),
                cases=reference['cases'], human_ground_truth_gate=gates,
                metrics=dict(precision=None, recall=None, false_alerts_per_hour=None,
                             alert_delay_seconds=None), training_performed=False,
                operational_alerts_validated=False, independently_reviewed=False,
                complete_recording_reviewed=False,
                conclusion='No proposals on these recordings. Sampled AI observations establish no unambiguous positive insertion reference. This does not measure missed events or false alarms.',
                findings=[
                    'IMG_1470 and IMG_1471 have zero personal-bag detections, although a stationary bag-like object is visible on the table in sampled raw views. The bag prerequisite is unavailable for these sequences.',
                    'Occluded hands, overlapping people, multiple products and edge views suppress proposals. Diagnostic counters are rule checks, not unique events or measured errors.',
                    'Phone-session relationships remain unconfirmed. All six recordings are consumed development evidence; Test.mp4 external provenance is unconfirmed.',
                    'The frozen weights and temporal policy were unchanged. The exporter was repaired after IMG_1470 lost three frames with short audio. Cached first-three results retain the earlier runner hash.'
                ])


def markdown(report):
    lines = ['# Sigmoix recorded-placement development audit', '',
             'Completed on 2026-11-04. [Open the video review](index.html).', '',
             f"Processed all {len(report['recordings'])} supplied recordings: **{report['total_frames']:,} normalized frames / {report['total_seconds']:.2f} seconds**. The frozen model and rules produced **{report['bag_proposals']} bag proposals and {report['pocket_region_proposals']} uncertain pocket-region proposals**.", '',
             '**Independent event accuracy is unmeasured.** Zero proposals does not establish that no insertion happened. AI review used sampled raw contact sheets, with denser views for one waist movement and Test.mp4; it did not cover every frame or establish human event truth. No unambiguous positive reference was established in that review.', '',
             '| Recording | Frames | Seconds | Bag proposals | Pocket-region proposals | AI cases |',
             '|---|---:|---:|---:|---:|---:|']
    for r in report['recordings']:
        lines.append(f"| [{r['clip']}]({r['clip']}/annotated.mp4) | {r['frames']:,} | {r['duration_seconds']:.2f} | {r['bag_proposals']} | {r['pocket_region_proposals']} | {r['ai_cases']} |")
    lines += ['', '## Findings', ''] + ['- ' + f for f in report['findings']]
    lines += ['', 'The 24 AI cases contain 15 ordinary-handling candidates, 1 basket-contact candidate and 8 uncertain intervals. These are review tasks, not verified negatives or positive insertion labels. In particular, the densely sampled IMG_1467 waist movement shows a free hand near the waist while the other arm moves toward the shelf; it does not establish a product entering a pocket.', '',
              'Precision, recall, false alerts/hour and alert delay remain **null** in [results.json](results.json). The actual human-reference evaluator rejected all six AI reference packages, as intended. [Frozen inputs](freeze.json), [run provenance](runs.json), and [AI observations](../../data/retail/placement_validation_v1/ai_observations.json) preserve source/model fingerprints and reviewer origin. Test.mp4 and IMG_1468 had prior proposal-output exposure; no new event outputs were consulted to select these cases.', '',
              '## Export repair and verification', '',
              'The original IMG_1470 export stopped at 1,107 frames because `-shortest` let shorter audio truncate its 1,110-frame video. Export now uses the video frame duration. Real-media checks retained 48/48 frames with short audio, long audio and no audio; the repaired actual clip retained 1,110/1,110. See [regression evidence](../placement_validation_v1/export_regression/verification.json). The unchanged model/policy results for the first three clips were reused only after fingerprint checks and retain their original runner hashes.', '',
              ('A fresh private website upload of IMG_1470 verified the installed repair separately at **1,110/1,110 frames**; its [verification file](production_export_regression/verification.json) records the actual hosted source/model hashes, repaired runner hash and protected range download.' if report['production_export_verification'] else 'Hosted export repair verification has not yet been recorded.'), '',
              '## Evidence still required', '',
              'A named human must review complete recordings, including missed events and negatives. Obtain separate recording sessions with clearly visible bag/pocket insertions and matched ordinary basket/shelf handling. Keep related sessions in one split and mark obscured outcomes uncertain. The prepared [review queue](../../data/retail/placement_validation_v1/human_review_queue.csv) has blank human decisions; the [reference template](../../data/retail/placement_events_v1/human_reference_template.json) remains unfilled.', '',
              'The main MERL object/action development data remains preserved. MERL action intervals do not supply personal-bag/pocket insertion truth, so it cannot fill this benchmark gap.', '',
              '## Public-source search', '',
              'The authors of [Shoplifting-Detection](https://github.com/1amitos1/Shoplifting-Detection) describe acted supermarket scenarios and provide eight small input GIF files. Seven byte-distinct samples were inspected locally; their full dataset requires contacting the authors. Reuse rights and original video timing were not established, so the GIFs were not trained on, published, or counted as an independent timed benchmark. [Inspection provenance](../placement_validation_v1/external_inspection/sources.json) records the downloads.', '',
              '[RetailS](https://github.com/TeCSAR-UNCC/RetailS) releases pose data rather than the raw RGB footage needed to validate this product/bag pipeline. Neither source supplied verified positive references for this audit.', '',
              '## Reproduce', '', '```bash',
              '.venv/bin/python scripts/run_placement_validation.py --output outputs/placement_validation_v2 --reuse-verified outputs/placement_validation_v1',
              '.venv/bin/python scripts/build_placement_validation_report.py',
              '.venv/bin/python -m unittest discover -s tests', '```', '',
              'No model training, threshold tuning or operational alarm activation was performed. The website remains a recorded-video review prototype.']
    return '\n'.join(lines) + '\n'


def page(report):
    data = json.dumps(report).replace('<', '\\u003c')
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sigmoix · Placement development review</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#10140f;color:#eaf0df}*{box-sizing:border-box}body{margin:0 auto;max-width:1500px;padding:32px}h1{font-size:clamp(28px,4vw,48px);margin:10px 0}h2{font-size:22px}p{line-height:1.6;max-width:100ch}a{color:#c3f878}button,select{font:inherit;background:#20281c;color:#eff5e7;border:1px solid #526246;border-radius:6px;padding:10px;cursor:pointer}button:hover,button[aria-pressed=true]{background:#c3f878;color:#15200c}button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid #c3f878;outline-offset:3px}.eyebrow{color:#c3f878;font-size:12px;letter-spacing:2px}.notice{background:#262619;border-left:4px solid #eac675;padding:16px}.stats{display:flex;gap:14px;flex-wrap:wrap;margin:24px 0}.stat{background:#1b2218;padding:18px;flex:1;min-width:145px}.stat strong{font-size:29px;display:block}.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(290px,1fr);gap:24px}.controls{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}video{width:100%;max-height:72vh;background:black;display:block}#case-list{max-height:75vh;overflow:auto;display:grid;gap:10px}.case{text-align:left;line-height:1.5}.case small{display:block;opacity:.8}.detail{background:#1b2218;padding:18px;margin:15px 0;min-height:130px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;min-width:620px}th,td{padding:12px;text-align:left;border-bottom:1px solid #3a4533;font-variant-numeric:tabular-nums}details{background:#1b2218;margin:20px 0;padding:18px}code{overflow-wrap:anywhere;font-size:12px}.muted{color:#b6bfab}footer{padding:20px 0;line-height:1.8}.error{color:#ffd099}@media(max-width:800px){body{padding:16px}.layout{grid-template-columns:1fr}#case-list{max-height:440px}.stat{min-width:120px;padding:12px}.stat strong{font-size:22px}.stat:last-child strong{font-size:18px}}
</style><body><header><div class="eyebrow">SIGMOIX AI · DEVELOPMENT AUDIT · 04 NOV 2026</div><h1>Review the visible evidence.</h1><p>Six supplied recordings, a frozen detector and temporal rules, and 24 sampled AI observations. Choose a recording or jump to a review case.</p></header>
<p class="notice"><strong>Independent event accuracy is unmeasured.</strong> No unambiguous positive insertion reference was established in the sampled AI review. Zero proposals does not establish that no insertion occurred. These observations are incomplete AI review, with no human verification.</p>
<div class="stats"><div class="stat"><strong id="frames"></strong>frames processed</div><div class="stat"><strong id="seconds"></strong>minutes of footage</div><div class="stat"><strong id="proposals"></strong>bag / pocket proposals</div><div class="stat"><strong>Unmeasured</strong>independent event accuracy</div></div>
<main class="layout"><section aria-label="Recording player"><div class="controls"><label>Recording <select id="recording"></select></label><button id="raw" aria-pressed="true">Raw source</button><button id="annotated" aria-pressed="false">Detection overlay</button></div><video id="video" controls playsinline preload="metadata"></video><p id="media-status" class="error" role="status"></p><div class="detail" id="detail" aria-live="polite">Select a case to view the AI observation and its sampling interval.</div><p class="muted">Playback uses normalized 24 FPS timing. Detection confidence is not insertion probability. Audio cues and operational alarms are not enabled in this review report.</p><div class="controls"><a id="video-download" download>Download current video</a><a id="events-link">Event JSON</a></div></section>
<section aria-label="AI observation cases"><h2>Cases for review</h2><p class="muted">15 handling candidates · 1 basket contact · 8 uncertain intervals. Human decisions remain blank.</p><div id="case-list"></div></section></main>
<section><h2>Recording results</h2><div class="scroll"><table><thead><tr><th>Recording</th><th>Frames</th><th>Seconds</th><th>Bag proposals</th><th>Pocket proposals</th><th>AI cases</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section><h2>What this check found</h2><ul id="findings"></ul><p>Precision, recall, false alerts per hour and alert delay remain unmeasured. Separate, completely reviewed sessions with clearly visible positive insertions are still needed. Existing MERL labels do not supply that event truth.</p></section>
<details><summary>Source and model provenance</summary><p id="provenance"></p><p>All six clips remain development-only evidence. The first three cached outputs preserve their original runner hashes; later clips use the export repair. AI case selection did not consult new event outputs; Test.mp4 and IMG_1468 had prior exposure.</p><p><a href="freeze.json">Frozen inputs</a> · <a href="runs.json">Run provenance</a> · <a href="results.json">Machine-readable report</a></p></details>
<footer><a href="results.md">Full audit and reproduction steps</a> · <a href="../../data/retail/placement_validation_v1/human_review_queue.csv">Human review queue</a> · <a href="production_export_regression/verification.json">Website export verification</a><br><span class="muted">Local project review. No public redistribution of external GIF samples.</span></footer>
<script id="report" type="application/json">''' + data + '''</script><script>
const report=JSON.parse(document.querySelector('#report').textContent),video=document.querySelector('#video'),select=document.querySelector('#recording');let mode='source',pendingTime=0;
const fmt=n=>n.toLocaleString('en-US'),show=s=>s.replaceAll('_',' ');
document.querySelector('#frames').textContent=fmt(report.total_frames);document.querySelector('#seconds').textContent=(report.total_seconds/60).toFixed(2);document.querySelector('#proposals').textContent=report.bag_proposals+' / '+report.pocket_region_proposals;
for(const r of report.recordings){const option=document.createElement('option');option.value=r.clip;option.textContent=r.clip;select.append(option);const tr=document.createElement('tr');for(const text of[r.clip,fmt(r.frames),r.duration_seconds.toFixed(2),r.bag_proposals,r.pocket_region_proposals,r.ai_cases]){const td=document.createElement('td');td.textContent=text;tr.append(td)}document.querySelector('#rows').append(tr)}
function setSource(time=0){video.pause();pendingTime=time;video.src=select.value+'/'+mode+'.mp4';document.querySelector('#media-status').textContent='';document.querySelector('#video-download').href=video.getAttribute('src');document.querySelector('#events-link').href=select.value+'/events.json';document.querySelector('#raw').setAttribute('aria-pressed',String(mode==='source'));document.querySelector('#annotated').setAttribute('aria-pressed',String(mode==='annotated'));video.load()}
video.addEventListener('loadedmetadata',()=>{video.currentTime=Math.min(pendingTime,Math.max(0,video.duration-.05))});video.addEventListener('error',()=>{document.querySelector('#media-status').textContent='Video could not load. Keep this page beside its recording folders, or serve the project locally.'});
select.addEventListener('change',()=>{document.querySelector('#detail').textContent='Select a case to view the AI observation and its sampling interval.';setSource()});for(const[id,value]of[['raw','source'],['annotated','annotated']])document.querySelector('#'+id).addEventListener('click',()=>{const time=video.currentTime||0;mode=value;setSource(time)});
for(const c of report.cases){const b=document.createElement('button');b.className='case';b.dataset.caseId=c.id;const title=document.createElement('span');title.textContent=c.id+' · '+c.clip+' · '+c.start_seconds+'–'+c.end_seconds+'s';const note=document.createElement('small');note.textContent=show(c.observation);b.append(title,note);b.addEventListener('click',()=>{select.value=c.clip;setSource(c.start_seconds);const detail=document.querySelector('#detail');detail.replaceChildren();const heading=document.createElement('strong');heading.textContent=title.textContent;const p=document.createElement('p');p.textContent=c.note;const sampling=document.createElement('small');sampling.textContent='Sampled every '+c.sampling_step_seconds+'s. Insertion truth not established; human decision pending.';detail.append(heading,p,sampling);for(const button of document.querySelectorAll('.case'))button.setAttribute('aria-pressed',String(button===b))});document.querySelector('#case-list').append(b)}
for(const text of report.findings){const li=document.createElement('li');li.textContent=text;document.querySelector('#findings').append(li)}const provenance=document.querySelector('#provenance');provenance.textContent='Frozen model signature: '+report.model_signature+'. AI observation SHA-256: '+report.reference_sha256+'.';setSource();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/placement_validation_v2')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/retail/placement_validation_v1/ai_observations.json')
    args = parser.parse_args()
    args.output, args.reference = args.output.resolve(), args.reference.resolve()
    report = collect(args.output, args.reference)
    (args.output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'results.md').write_text(markdown(report))
    (args.output / 'index.html').write_text(page(report))
    fields = ['case_id', 'source', 'source_sha256', 'normalized_sha256', 'start_seconds', 'end_seconds',
              'ai_observation', 'ai_note', 'human_verdict', 'human_reviewer', 'human_evidence']
    records = {r['clip']: r for r in report['recordings']}
    # A rebuild must never erase human decisions entered after this handoff.
    queue = args.reference.parent / 'human_review_queue.csv'
    if not queue.exists():
        with queue.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for c in report['cases']:
                r = records[c['clip']]
                writer.writerow(dict(case_id=c['id'], source=r['source'], source_sha256=r['source_sha256'],
                                     normalized_sha256=r['normalized_sha256'], start_seconds=c['start_seconds'],
                                     end_seconds=c['end_seconds'], ai_observation=c['observation'], ai_note=c['note'],
                                     human_verdict='', human_reviewer='', human_evidence=''))
    sampling_paths = [ROOT / f'outputs/placement_validation_v1/source_review/{name}/sampling.json'
                      for name in ['IMG_1467', 'IMG_1468', 'IMG_1469', 'IMG_1467_waist_35_40']] + [
                      args.output / f'source_review/{name}/sampling.json' for name in ['IMG_1470', 'IMG_1471', 'Test']]
    manifest = dict(annotation_origin='ai_visual_review', human_reviewed=False,
                    ai_observations_sha256=report['reference_sha256'],
                    sampling_manifests=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p),
                                             sampled_views=len(read(p)['samples'])) for p in sampling_paths],
                    sources=[{k: r[k] for k in ('clip', 'source', 'source_sha256', 'normalized_sha256', 'model_signature', 'runner_sha256')}
                             for r in report['recordings']])
    (args.reference.parent / 'provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('total_frames', 'total_seconds', 'bag_proposals', 'pocket_region_proposals', 'ai_case_counts', 'metrics')}, indent=2))


if __name__ == '__main__':
    main()
