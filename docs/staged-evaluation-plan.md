# New staged recordings and independent label review

The current three-session [evaluation](../outputs/aisle_multisession_review/results.md) uses existing MERL recordings and provisional AI labels. New staged footage and independent human annotations have **not** been collected. The frozen V5 model matched 19/28 products in 38 usable crops, including 5/11 products in multiple-product frames. This makes overlap coverage the immediate data priority.

Record twelve separate sessions of about 2–3 minutes each. Use the intended deployment camera for at least half; document camera placement and resolution. Make recording IDs before filming, and keep complete sessions in one split. Do not split adjacent frames from one recording between development and evaluation. Different takes from one recording session stay together.

| Session IDs | Split | Main coverage |
|---|---|---|
| DEV01, DEV02 | Development | One small packet, one bottle/can, large packet; empty hands and shirt graphics |
| DEV03, DEV04 | Development | Two and three products, overlapping in one hand and separate hands; rotate the items |
| DEV05, DEV06 | Development | Pickup, shelf return, basket placement, person/body occlusion; vary walking speed |
| EVAL01, EVAL02 | Reserved evaluation | Repeat single-product coverage with different performers/order and product instances |
| EVAL03, EVAL04 | Reserved evaluation | Repeat overlap coverage with different performers/order and product combinations |
| EVAL05, EVAL06 | Reserved evaluation | Repeat handling/occlusion coverage; include ordinary empty-handed movements |

Save full original clips under `data/raw/DEV01.mp4`, etc. Fill [the session manifest](../data/raw/staged_sessions.csv) with the actual filenames and metadata. Capture shelves, hands and receiving containers throughout each handling sequence. Record at a stable frame rate and preserve the original video. The current MERL demo accepts only 920×680 video and a fixed aisle crop; a different camera requires a reviewed camera/ROI configuration before running it. Do not crop new footage to imitate MERL and then claim shelf actions were evaluated.

Within each session, include a short empty-scene section, at least ten single-product movements, at least ten overlap movements, and at least five controlled pickup/return/basket-placement sequences. Include clearly visible and partially occluded phases. Vary product orientation and distance from the camera. Record the actual sequences in the event sheet rather than inferring event truth from detector output.

## Annotation work

For detection, sample frames from every scenario and annotate **every distinguishable visible product**. Keep reviewed empty frames. Draw tight boxes around visible extents; exclude hands, shoes, badges, clothing and containers unless separately defined as classes. Partly visible products get visible boxes; entirely hidden products have no inferred box. Flag uncertain instance count for a second reviewer. Record the number and reason for exclusions and report difficult-case coverage separately.

For future handling evaluation, the human annotator should record person ID, product instance ID, event start/end frame, event type (`pickup`, `shelf_return`, `basket_place`) and visibility status. Use `uncertain` where ownership or outcome cannot be determined. These event labels are a future evaluation asset; current software recognizes neither these actions nor ownership.

A human reviewer should check the raw image/video **before** seeing prediction overlays. For the existing MERL sample, use the [raw annotations](../outputs/aisle_multisession_review/annotations.json), raw numbered JPG files in the same folder, and [review sheet](../outputs/aisle_multisession_review/human_review.csv). Enter reviewer name, `accepted`, `corrected` or `uncertain`, and exact correction notes. Prioritize excluded crowded samples 5, 6, 13 and 14, and scored multiple-product samples 3, 4, 12, 28 and 29. None is human-certified until an actual named reviewer completes the review.

Keep proposed human corrections in a separate file. Preserve the original frozen evaluation. If labels change, create a revised benchmark and report the change; do not rewrite historical scores. A second human should adjudicate uncertain cases. Corrections to training labels require rebuilding derivatives before retraining.

## Evaluation procedure

1. Develop/retrain only on DEV sessions. Keep EVAL sessions and their labels outside tuning.
2. Before evaluation, freeze model checksum, confidence, NMS, input resolution, ROI configuration, sampling method, matching IoU and exclusion policy.
3. Evaluate reserved sessions once at those settings. Report per-session precision/recall, small-product and overlap recall, false positives on negative frames, exclusion rate, and all failure examples.
4. Evaluate tracking/association separately using human instance IDs; box detection scores do not measure association or tracking continuity.
5. Decide readiness for person-product association using reviewed detection coverage across sessions and the intended camera. The existing provisional sample does not establish readiness. Any further tuning consumes the evaluation set; use a fresh reserved session afterward.

## What is ready now

- Fixed V5 weights and settings are preserved.
- Existing MERL groups 32–34 were reserved across all takes; raw sample labels and exclusions were frozen before inference.
- The [review gallery](../outputs/aisle_multisession_review/index.html) shows every sample, including exclusions.
- Full videos, frame/coordinate verification, and slice results are available in the same evaluation folder once rendering completes.
- Recording metadata, event and human-review templates are provided.

Physical recording and independent human review remain to be done by people. The next model-improvement iteration should use reviewed DEV overlap examples and a fresh reserved evaluation set.

## Ready-to-use review page

Open [the independent review page](../outputs/aisle_multisession_review/human_review.html) in your browser. Inspect each raw frame, reveal the provisional boxes, draw corrections if needed, and enter your name and judgment. Save each draft and download the review JSON before closing. The page contains no detector predictions and does not overwrite frozen annotations. Uncertain cases need a second human reviewer. Browser storage is a convenience; retain the downloaded file.

Validate the downloaded file from the project directory:

```bash
.venv/bin/python scripts/validate_human_review.py /path/to/human_review_draft.json
```

This checks sources, names, statuses, bounds, and correction notes. It cannot authenticate a reviewer or certify annotation accuracy. Accepted and corrected judgments must still receive the planned independent adjudication before a revised evaluation is created. Keep the original benchmark unchanged.

For the concise handoff and intake command, see [your next actions](your-next-actions.md).
