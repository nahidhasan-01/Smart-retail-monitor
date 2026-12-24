"""Check exported real-store human review against the exact annotation draft."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASELINE=ROOT/'outputs/real_annotation_review/annotations.json'


def validate(review):
    original=json.loads(BASELINE.read_text())
    if review.get('schema_version')!=1 or review.get('benchmark')!='real_held_products_pilot':
        raise ValueError('Unsupported review schema')
    if review.get('annotation_sha256')!=hashlib.sha256(BASELINE.read_bytes()).hexdigest():
        raise ValueError('Review does not match the frozen annotation draft')
    rows=review.get('rows');expected={r['index']:r for r in original['rows']}
    if not isinstance(rows,list) or len(rows)!=len(expected):
        raise ValueError('Review must include all 40 frames')
    seen=set();counts=dict.fromkeys(('pending','accepted','corrected','uncertain'),0)
    for r in rows:
        if not isinstance(r,dict) or type(r.get('index'))!=int or r['index'] not in expected or r['index'] in seen:
            raise ValueError('Invalid or duplicate frame index')
        seen.add(r['index']);e=expected[r['index']]
        if r.get('source')!=e['source'] or r.get('source_frame')!=e['frame']:
            raise ValueError('Frame provenance differs')
        image=BASELINE.parent/e['image']
        if hashlib.sha256(image.read_bytes()).hexdigest()!=e['image_sha256']:
            raise ValueError('Review source image changed')
        status=r.get('human_status')
        if status not in counts:raise ValueError('Invalid review status')
        counts[status]+=1
        if status=='pending':continue
        if not isinstance(r.get('reviewer_name'),str) or not r['reviewer_name'].strip():
            raise ValueError('A completed review requires actual reviewer name')
        if type(r.get('excluded'))!=bool or not isinstance(r.get('boxes_xyxy'),list):
            raise ValueError('Missing boxes or exclusion status')
        for b in r['boxes_xyxy']:
            if not isinstance(b,list) or len(b)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in b):
                raise ValueError('Malformed box')
            a,c,d,f=b
            if not 0<=a<d<=e['width'] or not 0<=c<f<=e['height']:
                raise ValueError('Box outside image')
        note=r.get('correction_note','')
        if (status in ('corrected','uncertain') or r['excluded']) and (not isinstance(note,str) or not note.strip()):
            raise ValueError('Corrections, exclusions and uncertainty need a note')
        if status=='accepted' and (r['boxes_xyxy']!=e['boxes_xyxy'] or r['excluded']!=e['excluded']):
            raise ValueError('Changed annotations must be marked corrected')
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('review',type=Path);args=p.parse_args()
    counts=validate(json.loads(args.review.read_text()));print(json.dumps(counts,indent=2))
    print('Structure verified only. Human judgment and session independence still need confirmation; no training data changed.')


if __name__=='__main__':main()
