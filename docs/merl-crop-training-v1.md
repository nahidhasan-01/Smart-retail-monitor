# MERL crop-trained detector experiment v1

This experiment tests whether training at crop scale improves the joint visible-hand / handled-product detector. It does not implement pickup, return, contact, concealment, ownership, or a production detector. Existing defaults and historical experiments remain unchanged.

## Data and split

The source is the previously audited joint-complete v2 training set: 61 frames from subjects 1, 5, 8, 10, 12, 14, 16, 20, 22, 26. Each original full frame and each eligible overlapping 512-pixel crop becomes a training image. Any crop intersecting an object without fully containing its labeled box is rejected entirely. Visible fragments therefore cannot silently become background. Box coordinates are translated and normalized without guessing hidden extents.

The resulting set contains 286 images, including 135 images with no target boxes. Full-frame context remains represented. These negatives include stationary shelf stock, clothing, and regions without handled objects according to the existing joint-complete AI annotations. They are inherited references, not newly human-verified hard-negative annotations. Correlated crops do not constitute 286 independent scenes.

A new check set uses subjects 2, 6, 9, with all their sessions excluded from joint-model training. Four frames per video are selected deterministically: frame 100 and fractions 0.25, 0.5, 0.75 of the video. Twelve raw frames are reviewed before model inference. Each class has its own completeness flag; uncertain packaging counts and obscured hands are excluded per class. There are seven scored product boxes and eight scored hand boxes. This is a small development comparison with provisional AI references, not independent human accuracy. Subjects 35–41 remain reserved.

The previous tile experiment's 36 frames (subjects 23, 30, 31) are a separate consumed development regression set. They are never pooled with the new checks to claim new performance.

## Frozen method

Warm start: final v2 joint detector. Train 30 fixed epochs with 960-pixel inputs, batch 4, CPU, seed 42, AdamW, learning rate 0.0003, no mosaic, and modest geometric augmentation. Only the final checkpoint is evaluated. Trainer validation aliases training images and is fit-only; it cannot establish generalization.

Both weights use identical inference: original full-frame pass plus the same four overlapping 512-pixel tiles, confidence 0.25, model NMS IoU 0.45, class-aware merge IoU 0.45, and rejection within two pixels of internal tile boundaries. The original full-frame passes are also reported separately. Strict one-to-one IoU 0.5 matching is unchanged. No confidence calibration, threshold retuning, or label edits after evaluation.

The relative development gate requires more product matches, no increase in product false positives, no loss of hand matches, and no increase in hand false positives on the new checks, comparing both weights with identical tiled inference. Passing this small check would still not justify changing defaults.

Diagnostic videos compare original tiled inference on the left and crop-trained tiled inference on the right. They contain predictions, not ground-truth action labels. Native decoded video predictions can differ slightly from JPEG review predictions because of recompression. Scores use frozen review images only.

## Artifacts and reproduction

- Dataset: `data/retail/merl_crop_training_v1/manifest.json`
- Frozen new references: `scripts/annotations/merl_crop_training_v1_checks.json`
- Training and evaluation plans: `outputs/experiments/merl_crop_training_v1/`
- Side-by-side videos and image comparisons: `outputs/merl_crop_training_v1/index.html`
- Final weight: `outputs/experiments/merl_crop_training_v1/training/weights/last.pt`

```bash
# Build/train commands refuse to replace an existing experiment.
.venv/bin/python scripts/merl_crop_training_v1.py build
.venv/bin/python scripts/merl_crop_training_v1.py train
# Freeze after raw annotation review, before evaluation.
.venv/bin/python scripts/evaluate_merl_crop_training_v1.py freeze
.venv/bin/python scripts/evaluate_merl_crop_training_v1.py evaluate
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/verify_merl_crop_training_v1.py
```

Verification checks input/checkpoint/code hashes, subject separation, exact crop-label translation and normalized YOLO labels, sequential extraction of reviewed frames, all score/class-mask replays, and complete decoding of comparison clips. These checks verify implementation and provenance, not the correctness of provisional AI annotations.

## Results

New 12-frame check set; strict IoU 0.5 matches against provisional AI boxes. Unknown classes are excluded.

| Method | Hand TP / FP / FN | Product TP / FP / FN |
|---|---|---|
| original_full | 3 / 5 / 5 | 5 / 1 / 2 |
| original_tiles | 4 / 4 / 4 | 5 / 2 / 2 |
| crop_trained_full | 6 / 3 / 2 | 5 / 2 / 2 |
| crop_trained_tiles | 6 / 3 / 2 | 5 / 5 / 2 |

Development gate passed: **False**. Defaults unchanged. Training/checkpoint and source hashes verified; 118 tests passed; 273 comparison-video frames fully decoded.

Small-product diagnostics, separately by cohort: `{"new_check": {"original_full": {"matched": 0, "targets": 1}, "original_tiles": {"matched": 0, "targets": 1}, "crop_trained_full": {"matched": 0, "targets": 1}, "crop_trained_tiles": {"matched": 1, "targets": 1}}, "prior_development": {"original_full": {"matched": 1, "targets": 9}, "original_tiles": {"matched": 1, "targets": 9}, "crop_trained_full": {"matched": 3, "targets": 9}, "crop_trained_tiles": {"matched": 5, "targets": 9}}}`. The previous cohort is consumed development data; it is not fresh validation.

The sample is small, selected from the same camera, and reviewed by AI. It cannot establish production accuracy or performance on the user’s separate phone-video domain.
