# Aisle detector refinement

This iteration preserves the previous model and dataset. It adds 19 visually reviewed aisle crops from video groups 14 and 15 to a separate training dataset, `data/retail/aisle_products_v2`. Seven ambiguous original training crops are excluded and one overly loose product box is tightened. Validation group 12 and development-test group 13 remain unchanged. The version contains 76 training, 32 validation and 32 test images.

These labels remain provisional AI visual annotations. The audit targets obvious loose boxes and uncertain overlapping product instances; it does not constitute an independent human audit of every label. The excluded images and reasons are recorded in `v2_audit.json`. Product detection remains limited to the lower aisle ROI `[0,330,920,680]` in a 920x680 video. This iteration adds no shelf detection, action recognition or person-product association.

## Reproduce the dataset and refinement experiment

```bash
.venv/bin/python scripts/build_aisle_v2.py --destination data/retail/aisle_products_v2_rebuilt
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/train_aisle_products.py --dataset data/retail/aisle_products_v2 --model outputs/training/aisle_products_960/weights/best.pt --epochs 25 --freeze 10 --lr0 0.0002 --name aisle_products_v2
```

The rebuild refuses to overwrite an existing dataset. It uses the original sampling manifest plus stored new-frame indices and pixel box drafts. Image and label output was checked byte-for-byte against the actual refinement dataset. The warm-start model already learned from groups 10/11; those groups remain training data. The first ten layers are frozen during refinement. Each experiment selects its checkpoint using validation AP.

## Choose deployment confidence and duplicate suppression

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/calibrate_aisle_products.py --model outputs/training/aisle_products_v2/weights/best.pt --dataset data/retail/aisle_products_v2 --output outputs/calibration/aisle_products_v2/validation.json
```

The script uses **validation frames only** to sweep seven confidence thresholds and six NMS IoU thresholds. It selects maximum F1 at matching IoU 0.5, with ties preferring recall, precision, confidence and NMS IoU. A lower NMS IoU suppresses more overlapping boxes; it can also suppress genuinely distinct overlapping items. It verifies the chosen counts against actual model inference. We compare the calibrated validation F1 of the original and refined models and keep the better one; a tie keeps the original model.

The original model's validation calibration changed from 17 matches, 48 extras and 5 misses at confidence 0.25/NMS 0.7 to 15 matches, 8 extras and 7 misses at confidence 0.50/NMS 0.35. These are validation counts, not test results. Higher precision comes with reduced recall. The final selected model and settings are recorded in `outputs/calibration/selected_aisle.json`.

Evaluate the selected settings once on the existing development-test images, then use the same settings in the full-video runner:

```bash
.venv/bin/python scripts/evaluate_aisle_products.py --model PATH_TO_SELECTED_WEIGHTS --dataset data/retail/aisle_products_v2 --conf SELECTED_CONFIDENCE --nms-iou SELECTED_NMS_IOU --name aisle_v2_selected_test
.venv/bin/python scripts/run_aisle_video.py data/MERL_Shopping_Dataset/videos/13_1_crop.mp4 --model PATH_TO_SELECTED_WEIGHTS --product-conf SELECTED_CONFIDENCE --product-iou SELECTED_NMS_IOU --output outputs/aisle_refined_runs
```

Person confidence remains 0.25 by default; product settings are separate. The output summary records both settings. Tracking can still miss small products and change IDs after occlusion. Track counts are not accuracy measurements.

The reused test group is a development holdout, not a final untouched benchmark. A fresh video group, independently audited boxes and footage from other stores are needed before claiming general retail performance.

Validation checks and one-to-one detection scoring regression tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Completed result

The refined model did not beat the original calibrated validation F1, so the original weights were retained. Selected confidence 0.50/NMS 0.35 reduced test extras from 18 to 4, but matched only 8/29 products versus 16/29 previously. This is a precision-focused option with a substantial recall loss. The previous confidence 0.25/NMS 0.70 configuration remains available. Detailed results are in `outputs/evaluation/aisle_v2_selected_test/report.md`.

Run the selected configuration consistently with `.venv/bin/python scripts/run_selected_aisle.py`. It verifies the calibrated model checksum before evaluation and rendering. Repeated runs create additional output directories.
