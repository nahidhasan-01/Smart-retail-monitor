# Expanded MERL hand/product detector v2

The failure review, label audit, annotation expansion, fixed training run and new-subject development check are complete. **V2 improves over the V1 experiment, but still fails the preset development criteria. It is not integrated into tracking or event recognition.**

Open `outputs/merl_fullframe_v2/index.html` for side-by-side clips, complete check images, metrics, provenance and the annotation gallery. These are detector comparisons, not pickup, return, release, contact or ownership results. The baseline is the earlier joint hand/product experiment, not a claim that the existing default product pipeline was replaced.

## What changed

The prior error review identified duplicate/poorly localized hand predictions around held packets and missed small products. A separate audit conservatively excludes three prior training frames from subject20:1550,1600,1650. Their overlapping bottle/pale-packet extents could not be bounded confidently. Old annotations, checkpoints and scores remain untouched. The exclusions are recorded in `scripts/annotations/merl_fullframe_v2_audit.json`.

75 new raw frames were inspected across nine subjects. Training expansion subjects are1,5,8,12,16,22; checks are27,28,29. Initial prediction-free sampling uses frame100 plus fractions0.15,0.30,0.45,0.60,0.75,0.90 of each first-session video. Before any new-check inference, 12 additional check frames were extracted around visibly relevant shelf interactions. This produces a diagnostic mixture, not a natural-prevalence event sample.

The new examples include small packets, varied product orientations, multiple held items, visibly empty hands, shelf approaches, clipping and occlusion. All75 full-frame samples were visually inspected, with native coordinate views for the nonempty samples. Labels remain approximate AI-reviewed visible extents, not human-certified truth. No detector-produced pseudo-labels or interpolated boxes were accepted as ground truth.

28 of the42 new training frames have sufficiently exhaustive labels for both classes;14 are excluded. Combining them with33 retained V1 training frames gives **61 training images from10 subjects,99 hand boxes,59 product boxes and11 images without either visible target**. Dataset: `data/retail/merl_fullframe_v2`.

`visible_hand` means visible fingers/palm up to wrist; do not draw forearms or infer hidden anatomy. `handled_product` means a visibly manipulated item, not every stationary package on the shelves. Occluded contact and unclear product counts remain unknown. Partial class labels are never used as negative backgrounds in joint training.

The warmstart is the frozen V1 joint detector. Removing three rows from direct V2 training does not erase their earlier influence on those initial weights; that training history is explicitly retained in the provenance. No claim of retraining from a clean initialization is made.

## Separate checks

Whole subjects27,28,29, including every session, are excluded from both V1 and V2 joint training. The new check has33 frames:18 with complete hand labels (31 targets),19 with complete product labels (12 targets). Each class is scored only where its labels are sufficiently exhaustive. Frames with neither complete class remain in the visual gallery but contribute no counts. Unknown/hidden classes are not negatives.

The complete videos belong to the check partition, including unsampled and adjacent frames. Three 301-frame context windows are shown for qualitative comparison:27:2287–2587,28:1661–1961,29:2533–2833. These clip boundaries are not claimed to mark complete events or release times. Adjacent frames and repeated observations of one item are correlated;12 product targets are not12 independent interactions.

This is a new check for the joint detector task, within an already-used same-camera research dataset. It is not independent human-verified accuracy. Subjects35–41 remain reserved; the five real videos are not substituted into this evaluation.

## Fixed experiment

V2 fine-tunes V1 for40 fixed epochs at960 input size, batch4, CPU, seed42 and AdamW lr0.0007. Only final `last.pt` is evaluated, without check-set checkpoint selection. Both models use confidence0.25 and NMS IoU0.45. Matching remains confidence-ordered one-to-one IoU≥0.5; labels, matching and thresholds were not revised after results.

Trainer validation aliases training images only. Any trainer-generated metrics on that alias are fit diagnostics, not check performance. Check images were never passed to the trainer. The frozen plan hashes direct training files, source images/videos, baseline weights, annotation/audit files and code.

The gate requires hand precision≥0.6 and recall≥0.4, product precision≥0.6 and recall≥0.4, nondecreasing F1 for both classes with at least one strict improvement, and no recall decrease for any class with targets within a check subject. This is a development gate, not a production acceptance standard.

## Results

| Class / model | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Hands, V1 | 6 | 14 | 25 |30.0%|19.4%|
| Hands, V2 |10|10|21|50.0%|32.3%|
| Products, V1 |2|1|10|66.7%|16.7%|
| Products, V2 |4|1|8|80.0%|33.3%|

The expansion improves both classes and reduces false hand detections, but hand precision and both recalls remain below the frozen thresholds. V2 matches zero of the three small product targets for subject29. Qualitative review still shows hand/item confusion and poor localization around tiny held objects; larger packets are easier. These observations do not establish the sole cause of the misses, particularly given approximate AI labels and the small check size.

`region_diagnostics.json` reports strict matched-target counts by shelf proximity and target area. Those bands measure image geometry, not physical contact or temporal tracking continuity. All903 comparison frames were decoded and predictions exported to CSV in raw full-frame coordinates, with separate V1/V2 modes. No track IDs, ownership, detections through gaps or action outcomes were invented.

The failed gate is preserved. Existing defaults, original weights and historical results remain unchanged. Thresholds were not loosened to rescue the result. No contact accuracy, concealment result or production readiness is claimed.

## Verification and artifacts

102 repository tests passed. All75 new JPGs were checked against exact sequential source decoding and JPEG encoding. All61 training image/YOLO-label pairs were round-tripped. Subject separation includes warmstart training lineage. Frozen inputs, source videos, checkpoints and historical V1 data/labels were checked unchanged; both models’ scoring masks exclude incomplete classes. The903 output comparison frames were decoded in full and exported coordinates validated.

- New annotation review: `outputs/merl_fullframe_review_v2/index.html`
- New labels: `scripts/annotations/merl_fullframe_v2.json`
- Audit/exclusions: `scripts/annotations/merl_fullframe_v2_audit.json`
- Candidate, frozen plan and training results: `outputs/experiments/merl_fullframe_v2`
- Comparison clips, CSVs, decision and verification: `outputs/merl_fullframe_v2`

## Next development

Do not integrate this model into event recognition yet. The remaining errors justify a targeted experiment that preserves more detail around hands and tiny products, with more varied, carefully reviewed examples. Separate hand localization from product identification if a joint head continues confusing them. Freeze new evaluation sequences before that experiment; this check is now development evidence and cannot be reused as a fresh test.

A crop-based or higher-detail approach would still need a full-frame route for shelf objects and a check against empty hands/stock. It must not infer contact or release behind the shelf lip. Additional annotation quality review matters more than repeatedly extending training on the same tiny set.

Scripts refuse to overwrite completed versioned data/training/renders:

```bash
.venv/bin/python scripts/prepare_merl_fullframe_v2.py
.venv/bin/python scripts/extend_merl_fullframe_v2_checks.py
.venv/bin/python scripts/build_merl_fullframe_v2.py
.venv/bin/python scripts/train_merl_fullframe_v2.py
.venv/bin/python scripts/render_merl_fullframe_v2.py
.venv/bin/python scripts/verify_merl_fullframe_v2.py
.venv/bin/python scripts/finalize_merl_fullframe_v2.py
```

Annotations were placed through visual review between extraction and dataset build; extraction alone does not recreate reviewed boxes. Future experiments need new versioned paths.
