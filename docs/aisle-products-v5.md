# V5 audited product experiment

A later [missing-label audit](../outputs/aisle_v6_audit/results.md) corrected one omitted validation target in a separate V6 dataset. Historical V5 scores remain recorded against their original labels. Current fixed-model validation F1 against corrected labels is 0.681; see the [complete gallery](../outputs/aisle_v6_audit/index.html).

MERL Shopping Dataset; YOLO11n product detector in ROI [0,330,920,680]. Person detection uses pretrained yolo11n.pt on the full image. Separate trackers infer no ownership or actions. AI labels require independent human review.

Review [results](../outputs/aisle_v5_review/results.md), [label audit](../outputs/aisle_v5_review/review-notes.md), [fresh predictions](../outputs/aisle_v5_holdout/index.html), and [video verification](../outputs/aisle_v5_holdout/verification.json).

Groups 16, 20, 25 and 31 (all takes) remain outside training and validation. Group 30 is validation-only. Group 13 is a previously seen development holdout. These are same-camera sessions, not a cross-store benchmark.

The dataset builder refuses to overwrite a destination. Rebuild into a new path; preserved annotations, raw candidate crops and V4 dataset are required:

```bash
.venv/bin/python scripts/build_aisle_v5.py --destination data/retail/aisle_products_v5_rebuilt
.venv/bin/python scripts/products.py validate --dataset data/retail/aisle_products_v5_rebuilt
.venv/bin/python scripts/prepare_aisle_focus.py --source data/retail/aisle_products_v5_rebuilt --destination data/retail/aisle_products_v5_focus_rebuilt
```

Original training: 202 images, 142 boxes, 81 negatives. Training-only focus derivatives: 121 correlated crops. Validation: 70 images, 48 targets, 29 negatives. Independent image count remains 202 original training samples, and temporally sampled frames remain correlated even after filtering.

Recorded training command (use a new run name for reproduction):

```bash
.venv/bin/python scripts/train_aisle_products.py --dataset data/retail/aisle_products_v5_focus --model outputs/models/aisle_products_v4_selected.pt --epochs 30 --name aisle_products_v5 --freeze 0 --lr0 0.0001
.venv/bin/python scripts/calibrate_aisle_products.py --model outputs/models/aisle_products_v4_selected.pt --dataset data/retail/aisle_products_v5 --output outputs/calibration/aisle_v5_baseline/validation.json
.venv/bin/python scripts/calibrate_aisle_products.py --model outputs/training/aisle_products_v5/weights/best.pt --dataset data/retail/aisle_products_v5 --output outputs/calibration/aisle_v5_trained/validation.json
```

The frozen experiment plan requires improved validation F1 without reducing baseline recall. Calibration sweeps confidence/NMS on validation only and rechecks selected settings through actual inference. `scripts/select_aisle_v5.py` records the decision before fresh group-31 inference and requires matching immutable annotation hashes. Preserve frozen experiment artifacts; use a new experiment directory for a changed model or threshold. Do not use group 31 to tune another checkpoint.

Full selected video command:

```bash
.venv/bin/python scripts/run_aisle_video.py data/MERL_Shopping_Dataset/videos/31_1_crop.mp4 --model outputs/models/aisle_products_v5_selected.pt --product-conf 0.25 --product-iou 0.25 --imgsz 960 --output outputs/aisle_v5_holdout/video
.venv/bin/python scripts/verify_aisle_v5.py
.venv/bin/python scripts/report_aisle_v5.py
.venv/bin/python -m unittest discover -s tests -v
```

No frame limit is used. The output includes all 4093 frames at 30 FPS, 920×680 pixels, detections.csv and summary.json. Verification decodes every output frame, checks every detection row and confirms dataset/annotation/model locks.
