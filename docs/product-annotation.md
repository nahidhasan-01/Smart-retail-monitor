# MERL product detection pilot

This pilot contains frames from four videos. Groups 10 and 11 are training data, group 12 is validation data, and group 13 is reserved for testing. Other takes with those prefixes must stay in the same split. Filename prefixes are a conservative grouping rule; verify participant identities before expanding the dataset or claiming evaluation across unseen people.

Start the local annotation tool from the project directory:

```bash
.venv/bin/python scripts/products.py annotate
```

Open http://127.0.0.1:8765. Draw boxes, then click **Save and mark reviewed**. Reviews and YOLO labels are saved directly in `data/retail/products_pilot`. Return with Previous/Next to correct a review. Unreviewed images have no label file; an explicitly reviewed negative has an empty label file. Back up this folder before major edits. Run only one annotation server for a dataset at a time.

## Label policy

Class ID `0` means `product`. Draw tight boxes around every distinguishable individual retail item in the image, including shelf items and held items. Label the visible extent of partly occluded items. Do not infer a box for a completely hidden item. Do not label people, hands, shelves, bags or groups of indistinguishable items as products. Tiny shelf items may be impossible to distinguish; these images can contain unlabeled products, so this pilot needs careful review and is not a complete benchmark. Record ambiguous cases in a separate review note and agree on the policy before scaling up. Save an empty frame only after checking the full image.

The MATLAB action intervals select activity samples only. They do not create bounding boxes or inferred product labels. Raw interval midpoints are used as approximate frame indices; a possible one-frame indexing offset has no bearing on these manually reviewed detection samples. Provenance includes source, zero-based decoded video frame, time, dimensions and split.

Inspect the first batch for visibility and annotation consistency. If products are too small or hidden, additional close-up footage is needed. This initial set is a labeling feasibility pilot, not enough evidence for production accuracy.

## Validation, training and evaluation

After every image has been reviewed:

```bash
.venv/bin/python scripts/products.py validate
.venv/bin/python scripts/products.py train --epochs 50
```

Validation rejects unreviewed images, malformed boxes, missing labels, inconsistent review records, duplicate images across splits and group leakage. It requires product examples in all three splits. Do not add invented boxes just to pass validation.

Training uses the existing pretrained `yolo11n.pt`, one product class, 960-pixel input, a batch of two and CPU by default. Use `--device 0` only if CUDA works. It can be slow on CPU. Ultralytics prints the actual output directory; successive runs may have numbered directories.

Evaluate once after choosing model settings using validation data:

```bash
.venv/bin/python scripts/products.py evaluate --model outputs/training/products/weights/best.pt
.venv/bin/python run_video.py data/MERL_Shopping_Dataset/videos/13_1_crop.mp4 --model outputs/training/products/weights/best.pt
```

This custom model detects products only. A combined person/product detector needs a separate consistently annotated schema or separate person and product models. Review test precision/recall, small-item misses and shelf false positives; a tracking video alone does not establish accuracy. Keep test labels out of model tuning.

## Completed AI-assisted pilot

All 128 pilot frames have been reviewed by the assistant and saved with 7,175 individual product boxes, including 116 held-product boxes. See `outputs/product_annotation_review/index.html` for the gallery and `review-notes.md` for the method and ambiguous cases. Labels are AI-assisted and have not had an independent human audit. Restart any older annotation server before editing these labels, because it holds a stale manifest in memory.

The selected weights are `outputs/models/merl_products.pt`. The initial model completed 50 epochs. A second 20-epoch run on held-item crops was evaluated using validation data but did not outperform the initial model with person-crop refinement. The selected pipeline matched 7/26 held validation boxes and only 3/27 held test boxes at confidence 0.25 and matching IoU 0.5. Matching all test shelf boxes does not compensate for the weak held-item recall. See `outputs/product_demo/test_metrics.json` for per-frame results. This is a completed annotation/training feasibility pilot, not a solved held-product detector.

Generate combined person and product detections:

```bash
.venv/bin/python run_video.py data/MERL_Shopping_Dataset/videos/13_1_crop.mp4 --model outputs/models/merl_products.pt --person-model yolo11n.pt --person-crops --person-tiles --imgsz 960
```

This uses full-frame product predictions plus overlapping 256-pixel views around detected people. Cut-off tile-edge predictions are discarded and overlapping detections are merged. Person IDs are tracked; refined product boxes have no tracking ID. The pipeline does not infer product ownership or placement. Combined-mode CSV person IDs use the `person:` prefix; normal single-model CSV IDs retain their original integer format.

Repeat the frozen test pipeline evaluation without changing model settings:

```bash
.venv/bin/python scripts/product_pilot_metrics.py --model outputs/models/merl_products.pt --person-model yolo11n.pt --person-tiles --split test --output outputs/product_demo/test_metrics.json
```
