# Expanded real-store development annotations

Codex visually reviewed 40 additional frames from IMG_1467–IMG_1471, selected between the original pilot samples plus an early sample per clip. The frames were decoded sequentially; no original sampled frame is reused as a new candidate. Full-frame views guided 480x480 hand-area crops. Each new crop was inspected and labeled by visual review, and overlays were checked and corrected. No model predictions were automatically promoted to ground truth.

The combined dataset is `data/retail/real_held_products_development_v2`: **50 crops, 69 held-product boxes, two negative crops**. It retains the earlier 27 reviewed crops and adds 23 accepted crops. Of 80 candidates reviewed across both batches, 30 remain excluded because held status, visible extent or instance count is unclear. Excluded frames are not negative training examples. The original dataset and five raw videos remain unchanged.

Open [the new-frame gallery](../outputs/real_product_expansion/index.html), [status](../data/retail/real_held_products_development_v2/status.json), or [complete review decisions](../data/retail/real_held_products_development_v2/review.json). Annotations explicitly identify Codex as an AI reviewer and record `human_verified: false`.

## Label target and provenance

Class 0 is `held_product`, meaning a distinguishable visible product grasped or carried within the reviewed crop. Stocked products, people, hands and bags are not targets. Label separate visible held items separately and do not infer boxes for fully hidden objects. Clear grasp may be labeled even while an item touches a shelf; this does not imply pickup or return direction. These crop labels are not complete generic product annotations for the full video frame. A shelf-only crop is a valid negative for this target, not for a generic shelf-product detector.

All retained images store the source video, zero-based decoded frame, approximate timestamp, original-frame crop bounds, source image hash, crop hash, annotation provenance and grouping. Video hashes and frozen annotation-input hashes are verified. MOV reported/decoded frame-count differences still need presentation-timestamp investigation before precise temporal labeling.

## Validation

```bash
.venv/bin/python scripts/build_real_product_development_v2.py --validate
```

Validation checks retained/excluded membership, review/label agreement, duplicate source/frame pairs, duplicate image bytes, dimensions, finite box bounds, source/crop/video hashes and conservative grouping. The scripts refuse to overwrite a built dataset. Reproducing changed annotations requires a new destination/version.

## Training and evaluation status

All five videos are conservatively kept in one development group. Actual participant/session identities remain unknown. Related frames and manually chosen hand crops are correlated samples. No validation/test set is fabricated and no model is trained in this expansion stage. No train/validation/test configuration is generated. The small, positive-heavy set checks feasibility; it is not evidence of reliable deployment accuracy.

Independent real recordings remain necessary to complete the intended evaluation. They must use the intended fixed camera, include clear held items and normal/empty-hand browsing, and remain separate from this development group. Do not assume different filenames or alternate camera angles represent independent sessions. A deployment crop strategy also needs validation; manually positioning a crop using visible hands is not a deployable crop selector.

The corresponding source manifest is `session_manifest.csv` inside the V2 dataset. Unknown identities are intentionally blank. Once genuinely independent recordings are available, preserve their whole session groups for validation/test, annotate them with this target policy, and only then select training/model settings using validation data and report final test accuracy.
