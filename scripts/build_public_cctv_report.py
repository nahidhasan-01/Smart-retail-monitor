"""Build an offline review page from the frozen CCTV intake manifests."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/public_cctv_intake_v1'
DATA=ROOT/'data/retail/public_cctv_review_v1'


def main():
    manifest=json.loads((DATA/'manifest.json').read_text())
    clips=json.loads((OUT/'clips.json').read_text())
    summary=dict(client_date='2026-11-06',sources=manifest['source_count'],indoor_grocery_sources=manifest['indoor_grocery_sources'],
                 exterior_auxiliary_sources=manifest['exterior_auxiliary_sources'],source_frames=manifest['source_frames'],
                 source_seconds=sum(source['media']['duration_seconds'] for source in manifest['sources']),
                 excerpts=len(clips),excerpt_frames=sum(clip['frames'] for clip in clips),excerpt_seconds=sum(clip['duration_seconds'] for clip in clips),
                 selected_frames=len(manifest['rows']),bag_suggestions=sum(len(row['boxes']) for row in manifest['rows']),
                 status_counts=manifest['status_counts'],human_verified_frames=0,verified_insertion_events=0,
                 training_allowed=False,publication_allowed=False,precision=None,recall=None,event_accuracy=None,
                 production_changed=False,source_resolution=[320,240],complete_recordings_visually_reviewed=False,
                 limitation='Original-media reuse permission unresolved. Low resolution and occlusion prevent reliable insertion labels. Partial AI suggestions do not establish negatives or accuracy.')
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    accepted=[row for row in manifest['rows'] if row['boxes']]
    sheet=Image.new('RGB',(960,560),'#101612');draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(accepted):
        x=(i%3)*320;y=(i//3)*280
        sheet.paste(Image.open(OUT/'annotated_frames'/(row['id']+'.png')),(x,y+40))
        draw.text((x+6,y+4),row['video_id'],fill='#d4f7a5')
        draw.text((x+6,y+20),f"{row['time_seconds']:g}s | AI provisional bag body",fill='white')
    sheet.save(OUT/'annotation_review.jpg',quality=92)
    payload=json.dumps(dict(summary=summary,clips=clips,frames=manifest['rows'],sources=manifest['sources'])).replace('<','\\u003c')
    template=Path(__file__).with_name('templates')/'public_cctv_review.html'
    (OUT/'index.html').write_text(template.read_text().replace('__REVIEW_DATA__',payload))
    (OUT/'results.md').write_text('''# Grocery CCTV intake — 2026-11-06

Seven original CCTV files were acquired and fully decoded: six indoor grocery/convenience-store scenes and one exterior auxiliary scene. Original files remain unmodified. The review contains eight H.264 excerpts without audio, 28 native-resolution frames and five provisional AI bag-body suggestions. No detector or event model was trained or deployed in this intake.

| Measure | Result |
| --- | ---: |
| Original decoded frames | 12,628 |
| Original duration | 420.93 seconds |
| Excerpt frames | 4,435 |
| Excerpt duration | 147.83 seconds |
| AI bag-body suggestions | 5 |
| Uncertain/occluded frames | 13 |
| Context-only frames | 8 |
| Excluded title-card frames | 2 |
| Human-verified frames | 0 |
| Verified insertion events | 0 |

Open `index.html` for local playback and frame review. The default excerpt is ordinary bag carrying in a grocery aisle. Source filenames/categories are retained for provenance, not adopted as behavioral verdicts. Source captions selected candidate intervals; they are not complete object or insertion truth. The exterior clip is explicitly auxiliary. Two title-card frames are excluded from bag annotations.

All video is 320×240 pixels at 30 FPS. Page enlargement adds no detail. A five-second sampling pass and selected frame inspection do not constitute complete frame-by-frame review. One proposed box was removed after its overlay proved to cover a shirt/arm region; only the five retained suggestions appear in the current manifests and gallery.

The annotations cover selected objects only and are not exhaustive. Empty boxes mean unknown/context/excluded, never verified absence. No precision, recall, event accuracy, confidence scores, or independent holdout claims are produced. Scene relationships are provisional; two grocery sources may share a store. Nothing has been allocated to training or testing.

Original-media reuse rights remain unverified. The [UCF project](https://www.crcv.ucf.edu/projects/real-world/) is the original dataset reference; raw members were retrieved from a [third-party mirror](https://huggingface.co/datasets/jinmang2/ucf_crime) at a pinned revision. Its CC0 label does not establish underlying video rights. The [UCA author page](https://xuange923.github.io/Surveillance-Video-Understanding) specifies academic/research use; its [repository](https://github.com/Xuange923/Surveillance-Video-Understanding) also lists Apache-2.0. These statements do not clear the original raw videos for our training or publication. Files therefore remain local-inspection-only.

Next work is to resolve original-media permission and independently review relevant event intervals. Unverifiable insertion outcomes should remain uncertain. The existing alert prototype and deployed models are unchanged; this intake does not validate concealment alerts. New user-made recordings are not a prerequisite for continuing public-source research.

Reproduce preparation with `scripts/prepare_public_cctv_review.py`, then build this page with `scripts/build_public_cctv_report.py`. The human review CSV preserves blank human fields and refuses to revise evidence beneath a completed human review. See `verification.json` and `python-tests.txt` for checks.
''')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
