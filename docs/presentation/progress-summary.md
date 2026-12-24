# Professor presentation: retail video prototype progress

Prepared 8 October 2026 from saved project artifacts.

## Slide 1 — Research objective

Build a video system that detects retail products and people, tracks their movement, and eventually recognizes product-handling events such as pickup, shelf return and basket placement. Current completed scope: detection and tracking prototype. Handling-event recognition and theft detection are future objectives.

## Slide 2 — Dataset and annotation

- Source: MERL Shopping Dataset; existing overhead shopping footage, 920×680, 30 FPS for the evaluated clips.
- Created custom single-class `product` bounding-box annotations; these are project annotations rather than native MERL product-box ground truth.
- Detect products within lower aisle ROI `[0,330,920,680]` (920×350 crop).
- Current corrected annotation dataset: `data/retail/aisle_products_v6`.
- Original training: 202 images, 142 product boxes, 81 empty frames.
- Validation: 70 images, 49 boxes, 29 empty frames.
- Development-test split: 32 images, 29 boxes, 11 empty frames; previously seen group 13 is not a fresh independent test.
- Labels are provisional AI annotations; independent human certification remains pending. An image with no box may be a valid negative, not an annotation omission.

## Slide 3 — Models and pipeline

- People: pretrained YOLO11n (`yolo11n.pt`), applied to full frames.
- Products: custom fine-tuned YOLO11n, selected V5 checkpoint (`outputs/models/aisle_products_v5_selected.pt`).
- Tracking: ByteTrack-based pipeline with separate person/product tracks. IDs do not establish ownership or guarantee persistent identity.
- V5 training used 30 epochs; original training data plus 121 training-only focus derivatives. These derivatives are correlated crops, not 121 independent new recordings.
- Selected product inference: confidence 0.25, NMS IoU 0.25, image size 960.
- Pipeline exports annotated MP4, per-frame detection CSV and run summary JSON.

## Slide 4 — Iteration and quality checks

- Ran a pretrained baseline, then developed custom product annotations and multiple detector iterations.
- Improved labels, added product/negative examples, and selected V5 using validation data.
- Audited all 304 retained original crops; corrected one omitted partly occluded yellow packet in validation.
- Stored that correction in dataset V6. V6 is a label-dataset revision, not a newly trained model.
- Preserved original experimental outputs and hashes; checked bounds, label agreement and split isolation.
- Prepared a 48-image browser review tool, human review JSON validator and staged-recording intake checker.
- Latest executed regression suite: 23 tests passed. Passing software checks does not establish detector accuracy.

## Slide 5 — Corrected validation result

At fixed V5 settings and detection match IoU 0.5:

| Measure | Result |
|---|---:|
| True positives | 31 |
| False positives | 11 |
| False negatives | 18 |
| Precision | 73.8% |
| Recall | 63.3% |
| F1 | 0.681 |

Historical pre-correction validation F1 was 0.689. The decrease comes from correcting ground truth, not changing model weights.

## Slide 6 — Broader reserved-session evaluation

Evaluated the unchanged model on MERL groups 32, 33 and 34, first take of each, outside training and tuning. Sampled 16 raw frames per session before inference and locked labels/exclusions/settings.

- 48 sampled images; 38 scored.
- Excluded 5 exposure flashes and 5 ambiguous overlap/blur views before inference (10/48, 20.8%).
- 28 product targets: 19 matched, 2 false positives, 9 missed.
- Precision 90.5%; recall 67.9%; F1 0.776.
- No predictions on the 16 retained negative frames.

| Group | Targets | TP | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|
| 32 | 12 | 7 | 2 | 5 | 58.3% |
| 33 | 12 | 8 | 0 | 4 | 66.7% |
| 34 | 4 | 4 | 0 | 0 | 100.0% |

These metrics are from a small, same-camera, AI-labeled sample. Excluded difficult cases are not covered by these scores. Different sample results do not demonstrate model improvement between evaluations.

## Slide 7 — Demonstration and main finding

- Exported three complete videos for groups 32–34: 12,050 frames total, 30 FPS, 920×680.
- Decoded every exported frame and checked detection records.
- Earlier group-31 full video: 4,093 frames; separate historical experiment.
- Bottles/cans: 7/9 matched (77.8% recall).
- Small/clipped products: 9/15 matched (60.0%).
- Multiple-product frames: 5/11 targets matched (45.5%). Categories overlap.
- Main measured weakness: distinguishing overlapping individual products.

Demo: `outputs/aisle_multisession_review/index.html` links to full videos and frame examples. Green boxes are provisional annotations; magenta boxes are detector predictions in sample overlays. Video predictions are not human-certified ground truth.

## Slide 8 — Limitations and next work

Completed: dataset preparation, custom detector training, detection/tracking pipeline, label audit, reserved-session diagnostics, full video exports and review/intake tools.

Pending:
1. Independent human review of labels, with adjudication of uncertain cases.
2. Twelve new staged 2–3 minute sessions: six development, six reserved evaluation; emphasize overlapping products and intended camera conditions.
3. Camera/ROI configuration and reviewed annotations for the new footage.
4. Retraining on development sessions, then a frozen evaluation on reserved sessions.
5. Person–product association and temporal pickup/return/basket-placement recognition.

Not yet implemented or validated: product SKU recognition, ownership inference, handling-action recognition, theft detection, deployment-camera generalization or live production alerts.

Suggested spoken conclusion: “We have built and evaluated a retail person/product detection and tracking prototype. The current model detects many visible products, but overlapping products remain a major challenge. Our next milestone is human-reviewed data from the intended camera, followed by improved detection and handling-event modeling.”

## Evidence

- [V5 model and experiment](../aisle-products-v5.md)
- [Label audit and corrected validation](../../outputs/aisle_v6_audit/results.md)
- [Three-session results](../../outputs/aisle_multisession_review/results.md)
- [Demo gallery and full videos](../../outputs/aisle_multisession_review/index.html)
- [Recording plan](../staged-evaluation-plan.md)
