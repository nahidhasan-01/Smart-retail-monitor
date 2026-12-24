# MERL fixed-weight high-detail crop experiment

The crop inference experiment is complete. **It does not improve small-product recovery on the new check set, adds false detections, and is about6× slower on this CPU. Do not enable it by default.**

Open `outputs/merl_tiles_v1/index.html` for side-by-side comparisons, all new check images, frozen metrics, raw candidate/merge provenance and verification. No retraining, checkpoint selection, threshold adjustment, ownership or action inference was performed.

## Method frozen before inference

The checkpoint is the preserved full-frame V2 joint detector: `outputs/experiments/merl_fullframe_v2/training/weights/last.pt`. Both methods use input960, confidence0.25 and class-aware model NMS IoU0.45. Baseline is its normal full-frame pass. Candidate reuses that exact pass and adds four512×512 crops:

| Tile | Full-frame bounds x1,y1,x2,y2 |
|---|---|
| Upper left |0,0,512,512|
| Upper right |408,0,920,512|
| Lower left |0,168,512,680|
| Lower right |408,168,920,680|

These crops cover the full frame, including shelf stock and image edges, with at least20% overlap. Objects receive roughly1.8× the model input scale of the full-frame pass. Cropping does not restore information absent from the camera image.

Crop coordinates are translated back into the original920×680 frame. Detections within2px of an internal crop boundary are rejected as potentially truncated fragments; actual image-border detections may remain clipped. Full-frame detections remain available for objects not safely contained in a detail tile. Confidence-ordered class-aware IoU0.45 NMS merges duplicates across full and crop passes. Ties prefer the full-frame result. There is no extra containment matching, score boosting, synthetic box averaging, inferred detection through gaps or tracking identity.

A crop prediction with higher confidence can suppress a better-localized full-frame box. Including the full pass therefore does not guarantee nondecreasing recall. The experiment explicitly checks this tradeoff rather than assuming crops must help.

Settings, checkpoint, annotation/provenance, algorithm and scoring-code hashes were saved in `plan.json` before model inference. The candidate was not retuned after evaluation.

## New reviewed sequences

Subjects23,30,31 and every session of those subjects are excluded from the joint model’s training. Reserved subjects35–41 remain unused. Initial prediction-free samples use frame100 and fractions0.1 through0.9 of each first-session video. Six additional raw frames were selected around visible tiny-product interactions before inference, to inspect local motion and crop boundaries. These adjacent observations are correlated, not independent items or events.

36 new raw frames were individually inspected using full-frame samples and native coordinate views. Approximate AI visible-extent labels yield12 hand-complete frames with15 hand targets and20 product-complete frames with18 product targets. Nine product appearances have area≤1600px², using the same small-target definition as the preceding experiment. Labels and small-target membership were frozen before inference.

Unclear packet counts, hidden hands, strong blur and shelf-lip occlusion remain excluded per class. In particular, subject30 frames858,873,888 have uncertain overlapping red/green-white wrapper surfaces and are not used as product targets or negatives. Partial annotation boxes remain in the review record for transparency. Stationary shelf stock is not a handled product. Contact, release and ownership are not labels in this study.

Four new hand-negative frames and seven new product-negative frames provide empty-hand/empty-aisle/clipped-person controls. Both methods make zero false detections on those new negative frames. The candidate’s added false positives occur on other scored frames; they should not all be described as shelf-stock mistakes without visual attribution.

This is a small, same-camera AI review, not independent human-verified final accuracy. Three91-frame context clips show raw frames23:2466–2556,30:828–918,31:3638–3728. Their boundaries are not complete-event or release annotations. Video predictions use decoded raw frames; primary metrics use the frozen JPG review images, so small compression-related differences are possible.

## Primary result: new check

Strict confidence-ordered one-to-one IoU≥0.5 matching is unchanged.

| Class / method | TP | FP | FN |
|---|---:|---:|---:|
| Hands, full frame |10|4|5|
| Hands, full + crops |9|6|6|
| Products, full frame |9|3|9|
| Products, full + crops |9|7|9|
| Small products, full frame |1/9 matched|—|—|
| Small products, full + crops |1/9 matched|—|—|

The crop method fails the relative development gate: small-product matches must strictly improve; neither class may lose TP or gain FP on the new check or the prior regression panel. This is only a relative experimental criterion, not production acceptance. Defaults remain unchanged regardless of this small study.

## Secondary result: prior development regression

The33 older development frames from subjects27–29 are replayed only as regression evidence. The full-frame baseline reproduces the V2 experiment’s class counts exactly.

| Class / method | TP | FP | FN |
|---|---:|---:|---:|
| Hands, full frame |10|10|21|
| Hands, full + crops |10|17|21|
| Products, full frame |4|1|8|
| Products, full + crops |9|10|3|
| Small products, full frame |1/9 matched|—|—|
| Small products, full + crops |6/9 matched|—|—|

The older-set recovery is real under its frozen provisional labels, but comes with extra false positives, including five on product-negative frames. It does not replace the unsuccessful new-sequence result. Do not pool these sets or present the older6/9 as new accuracy.

Across all69 reviewed images,30 crop-edge fragments were rejected and146 duplicate observations suppressed. Raw candidates and suppression indices are preserved in `prediction_details.json`, allowing merge decisions to be inspected without changing the result.

## Cost and interpretation

Warmed CPU inference medians across69 images:18.4ms for the full pass and110.9ms for full+four crops+merging, approximately6.0×. This uses four PyTorch CPU threads and excludes image IO/annotation/rendering. The baseline full pass is reused exactly in the candidate calculation; these are sequential environment-specific timings, not end-to-end or realtime guarantees.

The evidence shows that enlarging input regions alone is insufficient for this checkpoint on new sequences. Some old small objects become detectable, while localization/class confusion and extra detections persist. This does not prove resolution is irrelevant or identify a single cause. A future crop-trained model would need scale-matched examples, empty-hand and stock negatives, careful hand/item boundaries and a fresh frozen check. Do not repeatedly tune these crop settings against this panel and call it a new test.

## Validation and artifacts

112 repository tests passed, including10 new tile/merging guards for coverage, arbitrary/small images, invalid dimensions, coordinate lifting, internal-versus-real image edges, invalid predictions, duplicate provenance, distinct classes/adjacent items, full-pass tie priority and avoiding synthetic boxes.

All36 new JPGs were checked byte-for-byte against sequential raw decoding and JPEG encoding. Frozen image/video/checkpoint/code/label hashes were verified. Recorded merge decisions and class-masked scores were replayed exactly; unknown classes were not treated as negatives. All273 raw context frames and273 comparison frames decoded completely. Exported CSV coordinates and frame metadata were validated. Existing weights/defaults and prior metrics remain unchanged.

- Comparison gallery: `outputs/merl_tiles_v1/index.html`
- Raw/annotation review: `outputs/merl_tile_review_v1/index.html`
- New frozen labels: `scripts/annotations/merl_tile_review_v1.json`
- Core inference: `scripts/merl_tiled_inference.py`
- Frozen study, predictions, timing, videos and decision: `outputs/merl_tiles_v1`

Versioned extraction/evaluation/render scripts refuse to overwrite completed outputs. Visual annotation was performed between extraction and evaluation; extraction alone does not recreate reviewed boxes.

```bash
.venv/bin/python scripts/prepare_merl_tile_review_v1.py
.venv/bin/python scripts/extend_merl_tile_review_v1.py
.venv/bin/python scripts/evaluate_merl_tiles_v1.py
.venv/bin/python scripts/render_merl_tiles_v1.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/verify_merl_tiles_v1.py
.venv/bin/python scripts/finalize_merl_tiles_v1.py
```

The verifier reads the preserved `outputs/merl_tiles_v1/tests.log`. Future experiments require new versioned paths.
