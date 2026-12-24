# First curated shopping-basket detector

Trained a separately versioned single-class YOLO11n basket detector on46 curated training images with28basket boxes and23negative images. Source web images and provisional AI corrections are not independent store-camera evidence.

| Held-out split | Images | TP | FP | FN | Precision | Recall | Negative-frame FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 18 | 10 | 0 | 1 | 1.000 | 0.909 | 0 |
| test | 10 | 6 | 0 | 1 | 1.000 | 0.857 | 0 |

Fixed development gate passed: **True**. Each split required precision>=0.8,recall>=0.7,and zero false detections on complete negative images. No thresholds or checkpoint selection were adjusted after results. Defaults remain unchanged.

## Method and verification

Warm start: local COCO-pretrained yolo11n.pt. Class0 is shopping_basket.40fixed epochs,input640,batch4,seed42,AdamW learning rate0.001,mosaic0.25 with final5epochs closed,modest rotations/translation/scale and horizontal flips. Final last.pt only. Trainer validation aliases training images and its metrics are fit-only;18validation and10test images were evaluated only after the final checkpoint hash was frozen. Matching is confidence-ordered one-to-one IoU>=0.5 at confidence0.25,NMSIoU0.45. This is the first basket-specific model, with no comparable basket baseline.

The two held-out photo sets have11and7reference baskets respectively; some images contain multiple baskets. Validation includes7negative images, test4. Source annotation mistakes were curated by AI and near-duplicate/group corrections recorded previously. Unknown remaining related stock-photo sources and label errors limit the result. The splits are now consumed development evidence for this experiment, not fresh final evidence for future tuning.

All151tests passed. Verification replayed source hashes,split groups,40completed epochs,checkpoint class,all28held-out-image scores,and the frozen gate. This verifies implementation and provenance, not human annotation correctness.

## Integration decision

**Not ready for store integration.** The 2,533-frame experimental combined demo emitted nine basket candidates. AI visual review of all nine found false boxes around the table, handbag and chairs. See outputs/shopping_baskets_v1/store_false_basket_review.jpg and store_demo_error_review.json. This is a posthoc error review, not exhaustive basket labeling or a video recall estimate. The photo development gate remains passed, but the store demo quality check failed. No thresholds or weights were changed after inspection.
Related phone development video, no exhaustive basket references or new detector accuracy. Existing person/product overlays preserved, new basket predictions from raw source. Not promoted to defaults. Silent nominal-FPS video.

The basket model has no person/product/action/ownership output. If a separate experimental combined video is rendered, it preserves previous person/product overlays and adds basket predictions from raw source. It is not new store-camera basket accuracy or a product-placement recognizer.

Artifacts: outputs/shopping_baskets_v1/index.html; outputs/experiments/shopping_baskets_v1/plan.json,report.json,checkpoint.json,verification.json,decision.json. The source curated dataset and all previous models remain preserved.
