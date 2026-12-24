# Reproduce the V4 product experiment

[Results](../outputs/aisle_v4_review/results.md) and [annotation gallery](../outputs/aisle_v4_review/index.html). Provisional AI labels; independent human audit pending.

The saved raw-frame annotations are `scripts/annotations/aisle_v4_annotations.json`. Groups 22, 23, 26 and 27 are training additions; group 24 adds validation. Groups 16, 20 and 25 (all takes) are withheld from tuning. Group 25 is evaluated only after selection is frozen. Earlier datasets and models remain preserved. Builders require unused destinations.

```bash
.venv/bin/python scripts/build_aisle_v4.py
.venv/bin/python scripts/prepare_aisle_focus.py --source data/retail/aisle_products_v4 --destination data/retail/aisle_products_v4_focus
.venv/bin/python scripts/train_aisle_products.py --dataset data/retail/aisle_products_v4_focus --model outputs/models/aisle_products_v3_selected.pt --epochs 30 --name aisle_products_v4 --freeze 10 --lr0 0.0003
.venv/bin/python scripts/calibrate_aisle_products.py --model outputs/models/aisle_products_v3_selected.pt --dataset data/retail/aisle_products_v4 --output outputs/calibration/aisle_v4_baseline/validation.json
.venv/bin/python scripts/calibrate_aisle_products.py --model outputs/training/aisle_products_v4/weights/best.pt --dataset data/retail/aisle_products_v4 --output outputs/calibration/aisle_v4_trained/validation.json
.venv/bin/python scripts/select_aisle_v4.py
.venv/bin/python scripts/report_aisle_v4.py
```

Training reruns receive a numbered output directory if the name exists. Point calibration at that actual checkpoint. Selection verifies model hashes and refuses a changed decision if an earlier group-25 selection has already been frozen. Do not tune using group-25 results.

The held-out source and exact sampled frame numbers are recorded in `outputs/aisle_v4_holdout/sources.json`; annotations and raw JPEG hashes are locked in `annotation_lock.json`. `dataset_lock.json` and `annotation_snapshot.zip` preserve the training/evaluation annotation state.

The exported model is product-only. Full-video rendering also uses pretrained `yolo11n.pt` for people. Use the exported JSON metadata for product confidence, NMS IoU and input size. Product boxes are limited to the lower aisle ROI; neither tracker establishes product ownership or handling actions.
