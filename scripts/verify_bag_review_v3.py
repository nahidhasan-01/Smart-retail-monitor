"""Verify the final local development alarm video and its actual model evidence."""
import csv
import hashlib
import json
from pathlib import Path

import cv2

from run_real_store_videos import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/bag_placement_review_v3'
EXPERIMENT=ROOT/'outputs/bag_placement_candidate_v3'
TRAIN=ROOT/'outputs/experiments/bag_entry_products_v3'


def verify_hashes(plan):
    for path,digest in plan['input_hashes'].items():assert sha(ROOT/path)==digest,path


def main():
    candidate=EXPERIMENT/'rescue_tracked'
    verify_hashes(json.loads((candidate/'plan.json').read_text()))
    verify_hashes(json.loads((OUT/'render-provenance.json').read_text()))
    checks=json.loads((EXPERIMENT/'existing-video-checks.json').read_text())
    assert checks['complete'] and checks['gate_passed'] and checks['frames']==7474 and checks['added_review_proposals']==0 and len(checks['runs'])==6
    verify_hashes(json.loads((EXPERIMENT/'video-check-plan.json').read_text()))
    for row in checks['runs']:
        folder=EXPERIMENT/'existing_checks'/row['source']
        verify_hashes(json.loads((folder/'plan.json').read_text()))
        assert sha(folder/'annotated.mp4')==row['annotated_sha256']
    objects=EXPERIMENT/'rescue_object_regression'
    object_report=json.loads((objects/'report.json').read_text());assert object_report['all_object_checks_passed'] and len(object_report['checks'])==7
    verify_hashes(json.loads((objects/'plan.json').read_text()))
    checkpoint=json.loads((TRAIN/'checkpoint.json').read_text());assert sha(ROOT/checkpoint['path'])==checkpoint['sha256']
    with (TRAIN/'training/results.csv').open() as stream:epochs=list(csv.DictReader(stream))
    assert [int(float(row['epoch'].strip())) for row in epochs]==list(range(1,21))
    train_plan=json.loads((TRAIN/'plan.json').read_text());data=ROOT/'data/retail/bag_entry_products_v3'
    assert sha(data/'manifest.json')==train_plan['dataset_manifest_sha256'] and sha(ROOT/'scripts/annotations/bag_entry_products_v3.json')==train_plan['review_sha256']
    manifest=json.loads((data/'manifest.json').read_text())
    for row in manifest['rows']:
        assert sha(data/row['image'])==row['image_sha256'] and sha(data/row['label'])==row['label_sha256']
        assert row['human_verified'] is False
    events=json.loads((OUT/'events.json').read_text());assert len(events['events'])==1 and events['events'][0]['verified_insertion'] is False
    alarm=json.loads((OUT/'alarm-export.json').read_text());assert sha(OUT/'review-alert.mp4')==alarm['sha256']
    assert events['events'][0]['time_seconds']==alarm['audible_event_times'][0]
    assert sha(OUT/'events.json')==alarm['events_sha256']
    audio=json.loads((OUT/'alarm-verification.json').read_text());assert audio['all_checks_passed'] and audio['alarm_tone_zero_before_inferred_event']
    browser=json.loads((OUT/'browser-verification.json').read_text());assert browser['all_checks_passed'] and all(browser['checks'].values()) and not browser['errors']
    cap=cv2.VideoCapture(str(OUT/'review-alert.mp4'));decoded=0
    while True:
        ok,image=cap.read()
        if not ok:break
        assert image.shape[:2]==(720,1280);decoded+=1
    cap.release();assert decoded==240
    config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert signature=='e7310236ce3412c23b509e71afaa3882837480503758572cbdbe31d9d273c396'
    for model in config['weights'].values():assert sha(ROOT/model['path'])==model['sha256']
    assert sha(ROOT/'scripts/upload_video_inference.py')=='742b23e078c25f19f53be94de8e9127e42e09833df9232f95f45d605ea572c5f'
    assert sha(ROOT/'scripts/placement_events_v1.py')==config['placement_review']['policy_sha256']
    original=ROOT/'data/test/1000058582.mp4';assert sha(original)=='c429f3b4a7b4e79ebce5a103b918f7277de28d80b560ddcf6f6c932e15cc4842'
    assert sha(Path('/home/abbas/Downloads/1000058582.mp4'))==sha(original)
    tests=(EXPERIMENT/'python-tests.txt').read_text();assert 'Ran 261 tests' in tests and tests.rstrip().endswith('OK')
    result=dict(all_checks_passed=True,original_source_sha256=sha(original),output_sha256=sha(OUT/'review-alert.mp4'),
                output_decoded_frames=decoded,duration_seconds=10,fps=24,dimensions=[1280,720],
                review_alarm_time_seconds=events['events'][0]['time_seconds'],manual_inference_boxes=False,manual_alarm_times=False,
                original_unmodified=True,training_epochs=20,training_images=len(manifest['rows']),negative_training_images=manifest['negative_images'],
                training_clip_consumed=True,source_labels_human_verified=False,independent_accuracy=False,
                rescue_object_check_panels_passed=7,existing_recordings_checked=6,existing_recording_frames=7474,
                existing_recording_review_cues=0,python_tests=261,browser_checks=len(browser['checks']),browser_errors=0,
                encoded_alarm_audio_verified=True,visual_alert_frames=audio['visual_alert_frame_range'],
                production_model_signature=signature,website_model_changed=False,live_alarm_enabled=False,
                supplemental_checkpoint=checkpoint,operational_alerts_validated=False)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
