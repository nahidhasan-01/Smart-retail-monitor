"""Report provisional sample accuracy separately from model confidence."""
import json,statistics
from pathlib import Path
from report_real_store_video_run import score
from run_real_store_videos import sha
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/sigmoix_test_demo_v1';SITE=ROOT/'sites/sigmoix-retail-demo/dist'
def main():
 data=json.loads((OUT/'detections.json').read_text());refs=json.loads((OUT/'review/annotations.json').read_text());classes=('person','held_product','shopping_basket');results={};scored=[]
 for kind in classes:
  scores=[]
  for r in refs['frames']:
   if kind=='held_product' and r['held_product_review']=='uncertain':continue
   pred=[(d['box'],d['confidence']) for d in data['frames'][r['frame']]['detections'] if d['class']==kind];counts=score(r[kind],pred);scores.append(dict(frame=r['frame'],counts=counts));scored.append(dict(frame=r['frame'],class_name=kind,counts=counts))
  totals={k:sum(r['counts'][k] for r in scores) for k in ('tp','fp','fn')};totals.update(precision=totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else None,recall=totals['tp']/(totals['tp']+totals['fn']) if totals['tp']+totals['fn'] else None,reviewed_frames=len(scores),reference_instances=totals['tp']+totals['fn'],excluded_frames=len(refs['frames'])-len(scores));results[kind]=totals
 summary=dict(median_inference_ms=statistics.median(r['inference_ms'] for r in data['frames'][5:]),mean_confidence={},detection_count={})
 for kind in classes:
  conf=[d['confidence'] for r in data['frames'] for d in r['detections'] if d['class']==kind];summary['mean_confidence'][kind]=statistics.mean(conf) if conf else None;summary['detection_count'][kind]=len(conf)
 metrics=dict(video=dict(duration_seconds=data['total_frames']/data['fps'],fps=data['fps'],width=data['width'],height=data['height'],total_frames=data['total_frames']),models=dict(person=dict(name='YOLO11n'),held_product=dict(name='Sigmoix V4'),shopping_basket=dict(name='Basket v1',experimental=True)),summary=summary,evaluation=dict(scope='10 sampled frames, AI-reviewed provisional references from this supplied clip. This is a small development check, not independent or human-verified accuracy.',human_verified=False,independent_accuracy=False,match_iou=.5,classes=results,held_product_excluded_frames=[r['frame'] for r in refs['frames'] if r['held_product_review']=='uncertain'],confidence_threshold=.25,notes='Precision: matched predictions / all predictions. Recall: matched references / all references. One-to-one IoU>=0.5. Frames are related; stocked shelf products are background for held_product. Pose, ownership and basket-placement events are not scored.'),capabilities=dict(baskets_experimental=True,ownership=False,placement_recognition=False,alerts=False),performance_note='CPU inference wall time for person+product+basket passes, including tracking/crop/merge. Median excludes first five warmup frames. Excludes render/encode/browser. Not end-to-end live FPS.',source_note='Supplied Test.mp4; original recording or generation provenance not provided.',source_sha256=sha(ROOT/'data/raw/Test.mp4'),annotation_sha256=sha(OUT/'review/annotations.json'))
 (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2));(OUT/'evaluation_rows.json').write_text(json.dumps(scored,indent=2));(SITE/'data/metrics.json').write_text(json.dumps(metrics,indent=2));(SITE/'data/review-annotations.json').write_text(json.dumps(refs,indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
