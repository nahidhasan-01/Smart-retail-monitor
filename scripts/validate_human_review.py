"""Validate an exported review without modifying the frozen benchmark."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def validate(data, original):
    if data.get('schema_version') != 1 or data.get('benchmark') != 'aisle_multisession_review':
        raise ValueError('Unsupported review schema or benchmark')
    expected = {r['index']: r for r in original['rows']}
    rows = data.get('rows', [])
    if len(rows) != len(expected) or {r['index'] for r in rows} != set(expected):
        raise ValueError('Review must contain every original frame exactly once')
    counts = dict.fromkeys(['pending', 'accepted', 'corrected', 'uncertain'], 0)
    for row in rows:
        source = expected[row['index']]
        if row.get('source') != source['source'] or row.get('source_frame') != source['frame']:
            raise ValueError(f"Source mismatch for frame {row['index']}")
        status = row.get('human_status')
        if status not in counts:
            raise ValueError('Invalid human status')
        counts[status] += 1
        if status == 'pending':
            continue
        if not isinstance(row.get('reviewer_name'), str) or not row['reviewer_name'].strip():
            raise ValueError('Completed judgments require a reviewer name')
        if not isinstance(row.get('excluded'), bool) or not isinstance(row.get('boxes_xyxy'), list):
            raise ValueError('Missing exclusion status or boxes')
        for box in row['boxes_xyxy']:
            if len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
                raise ValueError('Invalid box coordinates')
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 920 and 0 <= y1 < y2 <= 350):
                raise ValueError('Box outside crop')
        if status == 'accepted' and (row['boxes_xyxy'] != source['boxes_xyxy'] or row['excluded'] != source['excluded']):
            raise ValueError('Accepted judgment changes original labels')
        if (status in ('corrected', 'uncertain') or row['excluded']) and not row.get('correction_note', '').strip():
            raise ValueError('Corrections, uncertainty and exclusions require a note')
    return counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('review', type=Path)
    args = p.parse_args()
    original = json.loads((ROOT / 'outputs/aisle_multisession_review/annotations.json').read_text())
    counts = validate(json.loads(args.review.read_text()), original)
    print(json.dumps(counts, indent=2))
    print('Structural validation only. Reviewer identity and judgment require independent confirmation; uncertain cases require adjudication. No benchmark files changed.')

if __name__ == '__main__':
    main()
