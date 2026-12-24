"""Extract an unreviewed real-store feasibility batch; do not assign dataset splits."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/retail/real_products_pilot'


def main():
    sources = [ROOT / f'data/raw/IMG_{n}.MOV' for n in range(1467, 1472)]
    if DEST.exists():
        raise ValueError(f'Refusing to overwrite {DEST}')
    if not all(p.is_file() for p in sources):
        raise ValueError('All five original recordings must be present')
    (DEST / 'images/pending').mkdir(parents=True)
    (DEST / 'labels/pending').mkdir(parents=True)
    records, videos = [], []
    for source in sources:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f'Cannot open {source}')
        fps, declared = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        if count < 8 or fps <= 0:
            raise ValueError(f'Insufficient decoded frames: {source}')
        # Eight evenly spaced samples, excluding the endpoints. Sequential decoding
        # avoids relying on frame seeking in these MOV files with count discrepancies.
        indices = set(np.linspace(int(count*.08), int(count*.92), 8, dtype=int).tolist())
        cap = cv2.VideoCapture(str(source))
        index, selected = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in indices:
                image = f'images/pending/{source.stem}_f{index:06d}.jpg'
                if not cv2.imwrite(str(DEST/image), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f'Cannot save {image}')
                records.append(dict(image=image, split='pending', group='unconfirmed_recording_session',
                    source=source.relative_to(ROOT).as_posix(), frame=index,
                    time_seconds=round(index/fps, 4), timestamp_basis='nominal_fps_approximation',
                    decoder_time_seconds=cap.get(cv2.CAP_PROP_POS_MSEC)/1000,
                    width=frame.shape[1], height=frame.shape[0], reviewed=False, boxes=[]))
                selected += 1
            index += 1
        cap.release()
        if selected != 8:
            raise ValueError(f'Second decode did not produce all samples: {source}')
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                digest.update(chunk)
        videos.append(dict(source=source.relative_to(ROOT).as_posix(), sha256=digest.hexdigest(),
            nominal_fps=fps, declared_frames=declared, decoded_frames=count,
            count_discrepancy=declared-count, performer_id=None, session_id=None,
            split='pending', samples=selected))
    (DEST/'frames.json').write_text(json.dumps(records, indent=2)+'\n')
    (DEST/'sources.json').write_text(json.dumps(videos, indent=2)+'\n')
    print(f'Prepared {len(records)} unreviewed frames at {DEST}')


if __name__ == '__main__':
    main()
