# MERL full-frame hand/product detector v1

The annotation expansion, detector training and separate-subject development check are complete. **The new joint detector failed the frozen development criteria and must not replace the existing detector or feed the association/event pipeline.**

Open `outputs/merl_fullframe_v1/index.html` for the three diagnostic clips, scored check images, frozen results and training annotation gallery. These videos show detector predictions, not recognized pickup, return, contact or release.

## Expanded annotations

Four training subjects from the main MERL dataset were added: 10, 14, 20 and 26, first sessions. Raw windows are 10:400–850, 14:500–950, 20:1250–1700 and 26:450–900, inclusive, plus frame100 per source. All indexes are zero-based sequentially decoded frames. The four 451-frame clips preserve raw interaction context; their boundaries are not claimed to bracket every complete interaction or release. Whole subjects, including all sessions and adjacent sampled frames, stay outside the check partition.

44 raw frames were individually reviewed using full-frame contact sheets and native-detail coordinate views. Of these, 36 have sufficiently exhaustive labels for both target classes: 64 visible-hand boxes, 37 handled-product boxes, and four frames with neither visible target. Eight frames with uncertain hand/product boundaries or occlusion were excluded from joint training. No unknown object was converted into a training background.

Labels are approximate AI-reviewed visible extents, not human-certified truth. `visible_hand` includes visible fingers/palm up to the wrist, without inferred hidden anatomy. `handled_product` covers visibly manipulated items; stationary shelf stock is outside its scope. Multi-item examples are labelled where separable. Contact and release remain unknown and are not training classes. No shelf-contact positives were invented to make a contact classifier train.

Training labels: `scripts/annotations/merl_fullframe_v1.json`. Dataset and fit-only YAML: `data/retail/merl_fullframe_v1`. Complete training annotations and raw context are in `outputs/merl_fullframe_review_v1/index.html`.

## Development checks and frozen experiment

Subjects 32, 33 and 34 stay separate from training. Existing contact-pilot annotations provide 14 hand-complete images with 26 hand targets, and seven product-complete images with five product targets. Incomplete classes are excluded from scoring on a per-image, per-class basis. A check image without complete product labels is not a product-negative image. The old subject32 contact-pilot training label is used only as a check here; this experiment trains on subjects10/14/20/26 only.

This is a small same-camera development check on previously seen subjects and prior AI labels, not independent evaluation. The separate existing real videos and reserved MERL subjects35–41 were not used.

YOLO11n was fine-tuned for a fixed 30 epochs with 960 input size, batch4, CPU, seed42 and AdamW lr0.001. Only the final `last.pt` was evaluated; no check-set checkpoint selection, threshold adjustment or label revision followed the result. Trainer validation aliases the training images; any trainer-generated validation metrics are fit diagnostics, not check accuracy. Check images are never passed to the trainer.

Candidate inference uses confidence0.25 and NMS IoU0.45. Product baseline is the preserved MERL V5 detector on its original y330–680 crop, with confidence0.25 and NMS0.25; coordinates are translated back into the full frame. Check matching uses strict one-to-one IoU≥0.5. Baseline has no hand class, so no baseline hand accuracy is invented.

Before training, the plan froze the labels, dataset files, original checkpoints, script hashes, split, hyperparameters and criteria. Hand precision had to reach0.5 and recall0.25; product TP could not decrease or FP increase, with at least one product measure improving. The experiment failed this gate.

## Results

| Class / model | TP | FP | FN |
|---|---:|---:|---:|
| Visible hand, candidate | 8 | 10 | 18 |
| Handled product, baseline | 1 | 0 | 4 |
| Handled product, candidate | 0 | 0 | 5 |

Candidate hand precision is44.4% and recall30.8% under these provisional labels and strict matching. Product failure cannot be presented as an improvement merely because the detector processes the full frame. No outcome/contact accuracy is supported. The review contains few small check targets, so these figures must not be generalized to all MERL footage.

A post-evaluation fit-only diagnosis on the same36 training images matched42/64 hands and32/37 products. This shows the detector learned many training examples while failing the separate-subject product check. It does not establish the sole cause of that failure, and was not followed by retraining or threshold tuning.

Shelf-region diagnostics separately count strict matched targets near the shelf and above/straddling the old crop. They measure detection coverage, not continuous tracking retention or actual physical contact. Three diagnostic clips span the prior event windows, totaling1,093 fully decoded output frames. The predictions are exported as CSV in raw-frame coordinates. There are no fabricated detections through occlusion and no ownership/action inference.

The candidate and the failed result are preserved in `outputs/experiments/merl_fullframe_v1`. Pipeline defaults and original model checkpoints remain unchanged. The next experiment should address the diagnosed fit/transfer limitations using additional varied development sequences, including small packets, multiple handled items, empty reaches, motion blur and shelf approaches. Keep new check sequences separate; do not tune against this check set and present it as a fresh test.

## Verification

102 repository tests passed, including five new dataset-boundary tests for subject leakage across sessions, partial-image training exclusion, duplicate hashes, invalid full-frame boxes, and review provenance. All44 newly sampled images were byte-checked against sequential raw decoding and JPEG encoding. Input image/video/checkpoint and frozen dataset hashes were verified. The three prediction clips were decoded in full.

Reproduction scripts preserve completed versioned outputs and refuse overwriting:

```bash
.venv/bin/python scripts/prepare_merl_fullframe_v1.py
.venv/bin/python scripts/build_merl_fullframe_v1.py
.venv/bin/python scripts/train_merl_fullframe_v1.py
.venv/bin/python scripts/render_merl_fullframe_v1.py
.venv/bin/python scripts/verify_merl_fullframe_v1.py
.venv/bin/python scripts/finalize_merl_fullframe_v1.py
.venv/bin/python -m unittest discover -s tests
```

Use new versioned paths for a new experiment. No human review, independent evaluation or production readiness is claimed.
