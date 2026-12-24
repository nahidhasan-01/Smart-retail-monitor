# First trained aisle-product experiment

Latest fixed-model multi-session check: [results and limitations](../outputs/aisle_multisession_review/results.md), [review gallery and full videos](../outputs/aisle_multisession_review/index.html), and [new staged recording plan](staged-evaluation-plan.md). Overlapping products remain the main measured weakness; independent human annotations are pending.

Latest label audit: [complete retained annotations](../outputs/aisle_v6_audit/index.html) and [correction report](../outputs/aisle_v6_audit/results.md). One omitted validation product was corrected in `data/retail/aisle_products_v6`. The V5 model is unchanged; corrected validation F1 at its fixed settings is 0.681.

Latest: [V5 results](../outputs/aisle_v5_review/results.md) and [reproduction](aisle-products-v5.md). Selected export: `outputs/models/aisle_products_v5_selected.pt`; confidence 0.25, NMS IoU 0.25, input 960. The following paragraphs preserve prior experiments.

The latest V4 experiment is documented in `outputs/aisle_v4_review/results.md` and `docs/aisle-products-v4.md`. It added 34 original training frames with 29 product boxes and 9 validation frames with 4 boxes. After 30 training epochs, the new model achieved validation F1 0.632 versus 0.658 for V3 on the same expanded validation set, so V3 weights were retained. The latest selected export is `outputs/models/aisle_products_v4_selected.pt` (identical V3 weights), input 960, confidence 0.5, NMS IoU 0.55. Fresh group-25 evaluation matched 10/20 products (50% recall) with four false positives; it remains a small provisional AI-labeled evaluation. Group-20 results below are preserved and were not used for tuning. Review new labels in `outputs/aisle_v4_review/index.html` and frozen predictions in `outputs/aisle_v4_holdout/index.html`.

The earlier V3 expansion is documented in `outputs/aisle_v3_review/results.md`. Its corrected dataset has 169 original training images from seven groups, 47 validation images from groups 12 and 19, and a fresh evaluation from group 20. The selected new YOLO11n product checkpoint is `outputs/models/aisle_products_v3_selected.pt`: input 960, confidence 0.5, NMS IoU 0.55. Validation F1 improved from 0.648 to 0.677, mainly through fewer false positives. Fresh group-20 evaluation matched only 8/28 provisional product boxes (28.6% recall), with four false positives. Detection remains inadequate for dependable action recognition. The original group-16 result below belongs to the earlier model and a different sample; it is not a direct comparison. Review new labels in `outputs/aisle_v3_review/index.html` and fresh predictions in `outputs/aisle_v3_holdout/index.html`.

The audited v2 dataset, validation-selected model and fresh group-16 evaluation are documented in `outputs/fresh_holdout_review/results.md`. The selected exported checkpoint is `outputs/models/aisle_products_selected.pt`, with 960-pixel input, product confidence 0.5 and NMS IoU 0.35. The 25-epoch v2 refinement did not outperform the original aisle model on validation. Fresh group-16 sampling matched 5/9 provisional product boxes across 23 evaluated images, with zero false positives; one ambiguous frame was excluded before inference. Open `outputs/fresh_holdout_review/index.html` to inspect all samples. This small result does not establish reliable generalization.

The first experiment focuses on individual carried products in the lower aisle region of MERL videos. In each 920x680 frame, products use the crop `[0, 330, 920, 680]`, yielding a 920x350 image. This deliberately excludes shelf displays. Products fully above the crop boundary are outside the scope; this detector cannot measure shelf pickup or complete handling sequences. Model outputs mean **visible product**, not an action or a person-product association.

The original full-frame pilot and its user labels are preserved in `data/retail/products_pilot`. Its saved shelf-group boxes do not describe individual products. The separate crop dataset is `data/retail/aisle_products_pilot`.

## Labels and splits

Codex inspected all 128 crops, drafted boxes using their visible extents and inspected box overlays. These are provisional AI visual annotations, not independently human-verified ground truth. Ambiguous tiny, overlapping and partially clipped products need a human audit. Labels must not be treated as a trusted production benchmark. Pixel boxes and exact sampled filenames are preserved in `scripts/annotations` for reproducibility.

| Split | Video groups | Images | Boxes | Empty crops |
|---|---|---:|---:|---:|
| Train | 10, 11 | 64 | 64 | 19 |
| Validation | 12 | 32 | 22 | 13 |
| Test | 13 | 32 | 29 | 11 |

Grouping uses filename prefixes. All other takes of those groups must remain in the same split. Participant identity was not independently verified. The videos share the camera, background and products; test performance is within this camera setup, not evidence of performance in another store.

Review overlay images in `outputs/aisle_product_review`. To correct annotations:

```bash
.venv/bin/python scripts/products.py annotate --dataset data/retail/aisle_products_pilot --port 8766
```

Use http://127.0.0.1:8766. The class is an individual visible product. Include all identifiable products inside the crop, including partly visible products at the top edge; exclude people, shoes, hands, lanyards and shelves. Draw tight axis-aligned boxes around the visible product portion, never infer hidden extent. Completely hidden products have no box. Small ambiguous fragments need a second review rather than an invented label. Changes made in the annotator affect the dataset; the original pixel draft remains a historical snapshot.

## Training and evaluation

```bash
.venv/bin/python scripts/products.py validate --dataset data/retail/aisle_products_pilot
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/train_aisle_products.py
.venv/bin/python scripts/evaluate_aisle_products.py --model outputs/training/aisle_products_960/weights/best.pt
```

Training uses pretrained `yolo11n.pt`, one product class, CPU, four threads, 960-pixel input, batch four, seed 42, AdamW and 60 epochs. Checkpoint selection uses validation only. The actual save directory is printed; repeated runs get numbered directories. Configuration and per-epoch metrics are stored with the weights. An initial 640-pixel run stopped at epoch 21 and was evaluated first. The longer 960-pixel experiment was motivated by weak validation and initial default-threshold results. Checkpoints are chosen with validation data. The test split is now a development holdout; a fresh untouched video group and independently checked labels are needed for a final benchmark. `evaluation.json` includes standard detection AP plus fixed-confidence precision/recall at confidence 0.25 and IoU 0.5, including false positives on negative crops. AI label uncertainty limits all metrics.

## Video demo

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/run_aisle_video.py data/MERL_Shopping_Dataset/videos/13_1_crop.mp4 --model outputs/training/aisle_products_960/weights/best.pt
```

This script runs pretrained person detection on the full image and the custom product model on the aisle crop. It draws both on a full-size output video. Exported product coordinates include the 330-pixel vertical offset. The horizontal yellow line marks the product ROI boundary. Person and product track IDs use separate namespaces; matching numbers do not mean an association. ByteTrack can lose small products through occlusion. No concealment, placement or suspicious-action classification is implemented.

## Rebuild the initial crop dataset

After preparing the exact original 128-frame full-frame pilot, use a new destination:

```bash
.venv/bin/python scripts/build_aisle_pilot.py --destination data/retail/aisle_products_rebuilt
```

The rebuild checks sampled filenames and dimensions, writes the stored initial box draft and validates the result. It refuses to overwrite an existing destination. Do not rebuild over corrected labels.
