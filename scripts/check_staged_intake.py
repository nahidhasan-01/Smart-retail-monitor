"""Inspect staged recordings without training, predicting, or changing labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
from validate_human_review import validate

ROOT = Path(__file__).resolve().parents[1]


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Video cannot be opened')
        fps = cap.get(cv2.CAP_PROP_FPS)
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count, dimensions = 0, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            shape = [frame.shape[1], frame.shape[0]]
            if dimensions is not None and dimensions != shape:
                raise ValueError('Video dimensions change within recording')
            dimensions = shape
            count += 1
        if not count or not fps > 0:
            raise ValueError('Empty video or invalid nominal FPS')
        if declared > 0 and declared != count:
            raise ValueError(f'Decoded {count} frames, container declares {declared}')
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        return dict(frames_decoded=count, nominal_fps=fps, dimensions=dimensions,
                    duration_seconds=count / fps, sha256=digest.hexdigest())
    finally:
        cap.release()


def check_sessions(rows, project):
    expected = {f'{prefix}{i:02}': split for prefix, split in [('DEV', 'development'), ('EVAL', 'evaluation')] for i in range(1, 7)}
    if len(rows) != 12 or {r['session_id'] for r in rows} != set(expected):
        raise ValueError('Manifest requires DEV01–DEV06 and EVAL01–EVAL06 exactly once')
    sessions, hashes, paths = [], {}, set()
    for row in rows:
        sid = row['session_id']
        if row['split'] != expected[sid]:
            raise ValueError(f'{sid}: split does not match reserved plan')
        path = (project / row['video_path']).resolve()
        try:
            path.relative_to((project / 'data/raw').resolve())
        except ValueError:
            raise ValueError(f'{sid}: recording must be inside data/raw')
        if path in paths:
            raise ValueError(f'{sid}: duplicate recording path')
        paths.add(path)
        result = dict(session_id=sid, split=row['split'], video_path=row['video_path'])
        if not path.is_file():
            result.update(status='missing', next_action='Record this session and place the original clip at the planned path')
        else:
            try:
                result.update(inspect_video(path))
                digest = result['sha256']
                if digest in hashes:
                    raise ValueError(f'Identical clip also supplied as {hashes[digest]}; sessions must be independent')
                hashes[digest] = sid
                absent = [field for field in ('performer_id', 'camera_id') if not row.get(field, '').strip()]
                mismatch = []
                for field, actual in [('width', result['dimensions'][0]), ('height', result['dimensions'][1]), ('fps', result['nominal_fps'])]:
                    value = row.get(field, '').strip()
                    if value and abs(float(value) - actual) > .01:
                        mismatch.append(field)
                if mismatch:
                    raise ValueError('Manifest metadata differs from video: ' + ', '.join(mismatch))
                result['missing_metadata'] = absent
                result['status'] = 'needs_metadata' if absent else 'decoded'
                result['roi_configuration_required'] = True
                result['duration_outside_plan'] = not 120 <= result['duration_seconds'] <= 180
                result['human_label_status'] = row.get('human_label_status', 'pending')
            except (ValueError, OSError) as exc:
                result.update(status='invalid', error=str(exc))
        sessions.append(result)
    return sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, help='Downloaded human review JSON')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/staged_intake/status.json')
    args = parser.parse_args()
    with (ROOT / 'data/raw/staged_sessions.csv').open(newline='') as stream:
        sessions = check_sessions(list(csv.DictReader(stream)), ROOT)
    review = dict(status='missing', next_action='Review 48 images and download human_review_draft.json')
    if args.review:
        try:
            original = json.loads((ROOT / 'outputs/aisle_multisession_review/annotations.json').read_text())
            counts = validate(json.loads(args.review.read_text()), original)
            review = dict(status='needs_adjudication' if counts['uncertain'] else 'incomplete' if counts['pending'] else 'structurally_complete', counts=counts, file=str(args.review), independently_verified=False)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            review = dict(status='invalid', error=str(exc))
    report = dict(sessions=sessions, human_review=review, training_ready=False,
                  note='Intake only. Successful decoding does not verify session independence, frame timing, human accuracy, or label readiness. Configure camera ROI and annotate staged footage before training; reserve EVAL sessions outside tuning.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f"Recordings decoded: {sum(s['status'] in ('decoded', 'needs_metadata') for s in sessions)}/12")
    print(f"Human review: {review['status']}. Training readiness: pending reviewed staged annotations and camera configuration.")
    print(args.output)
    if any(s['status'] == 'invalid' for s in sessions) or review['status'] == 'invalid':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
