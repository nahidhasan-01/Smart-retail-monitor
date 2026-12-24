"""Verify frozen source/annotation provenance and derived excerpt alignment."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_public_cctv_review import validate_review_row
from intake_public_cctv import sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/public_cctv_intake_v1'
DATA=ROOT/'data/retail/public_cctv_review_v1'


def frame(path,index):
    cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=cap.read();cap.release()
    if not ok:raise ValueError('Unreadable verification frame')
    return image


def main():
    manifest=json.loads((DATA/'manifest.json').read_text());clips=json.loads((OUT/'clips.json').read_text())
    assert sha(DATA/'manifest.json')==(DATA/'manifest.sha256').read_text().strip()
    catalog={source['id']:source for source in manifest['sources']}
    for source in catalog.values():assert sha(ROOT/source['source'])==source['source_sha256']
    with (DATA/'human_review_queue.csv').open() as stream:queue={row['id']:row for row in csv.DictReader(stream)}
    assert set(queue)=={row['id'] for row in manifest['rows']}
    for row in manifest['rows']:
        validate_review_row(row)
        assert sha(DATA/row['image'])==row['image_sha256']
        assert np.array_equal(frame(ROOT/row['source'],row['frame']),cv2.imread(str(DATA/row['image'])))
        saved=queue[row['id']]
        assert saved['ai_status']==row['annotation_status'] and json.loads(saved['ai_boxes'])==row['boxes']
        assert all(saved[key]=='' for key in ['human_verdict','reviewer','evidence'])
    alignment=[]
    for clip in clips:
        assert sha(OUT/clip['file'])==clip['sha256']
        source=catalog[clip['video_id']]
        for index in [0,clip['frames']//2,clip['frames']-1]:
            original=frame(ROOT/source['source'],clip['source_start_frame']+index)
            excerpt=frame(OUT/clip['file'],index)
            error=float(np.abs(original.astype(np.int16)-excerpt.astype(np.int16)).mean())
            if error>10:raise ValueError('Excerpt source-frame alignment/re-encode error too large')
            alignment.append(dict(clip_id=clip['id'],excerpt_frame=index,source_frame=clip['source_start_frame']+index,mean_absolute_pixel_error=round(error,4)))
    config=json.loads((ROOT/'configs/upload_inference_v2.json').read_text())
    signature=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert signature=='e7310236ce3412c23b509e71afaa3882837480503758572cbdbe31d9d273c396'
    weights={name:sha(ROOT/info['path']) for name,info in config['weights'].items()}
    assert all(weights[name]==info['sha256'] for name,info in config['weights'].items())
    assert sha(ROOT/config['postprocessor'])==config['postprocessor_sha256']
    assert sha(ROOT/config['placement_review']['policy_path'])==config['placement_review']['policy_sha256']
    runner=sha(ROOT/'scripts/upload_video_inference.py')
    assert runner=='742b23e078c25f19f53be94de8e9127e42e09833df9232f95f45d605ea572c5f'
    tests=(OUT/'python-tests.txt').read_text();assert 'Ran 229 tests' in tests and tests.rstrip().endswith('OK')
    browser=json.loads((OUT/'browser/verification.json').read_text());assert all(browser['checks'].values()) and not browser['errors']
    result=dict(all_checks_passed=True,source_files_sha_verified=len(catalog),original_source_frames_decoded_on_intake=manifest['source_frames'],
                frame_sha_and_exact_source_pixel_matches=len(manifest['rows']),excerpt_sha_verified=len(clips),
                excerpt_frames_decoded_on_preparation=sum(clip['frames'] for clip in clips),excerpt_alignment_checks=alignment,
                review_queue_matches_current_ai_evidence=True,human_review_fields_blank=True,manifest_sha256=sha(DATA/'manifest.json'),
                python_tests=229,browser_checks=len(browser['checks']),browser_errors=0,production_config_signature=signature,
                frozen_weights_sha256=weights,production_runner_sha256=runner,production_unchanged=True,
                precision=None,recall=None,event_accuracy=None,training_performed=False,publication_performed=False,
                commercial_media_rights_verified=False,human_verified=False)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['all_checks_passed','source_files_sha_verified','frame_sha_and_exact_source_pixel_matches','excerpt_sha_verified','python_tests','browser_checks','production_unchanged']},indent=2))


if __name__=='__main__':main()
