# Product-error audit and separate-domain data expansion

This stage prepares stronger product supervision and a larger reserved check set before another training experiment. It preserves all historical videos, annotations, model weights, scores and defaults. No model was trained and no new check predictions were generated in this stage.

## What the latest errors actually show

On the crop-training experiment's consumed 12-frame cohort, five product predictions were false under the unchanged one-to-one IoU 0.5 criterion. Four were package-part/duplicate predictions: three fragments on one dark packet in subject 2 frame 2852, and an extra nested box on the yellow packet in subject 6 frame 1900. The fifth was a dark-packet box with insufficient extent in subject 6 frame 950. There were two corresponding unmatched product references. No product false positives occurred in the three scored negative frames.

Thus fingers, clothing and shelf stock are useful preventive controls, but are not established explanations for these five false boxes. The audit keeps both source references and predictions, and does not alter the earlier scores or reuse these check frames for training.

## New review

Raw images were selected before any new model inference. MERL adds six frames per training subject (3, 7, 11, 15) and ten candidate check frames per reserved subject (4, 13, 17, 19). All other sessions of those check subjects remain outside the joint-model warm-start training lineage and the new export. Subjects 35–41 remain untouched.

Phone footage contributes four exact historical runtime search windows from each of IMG_1467–IMG_1471. Windows are selected by temporal fractions and reproduced from sequential source decoding; they are not new detector proposals. The five videos remain one unconfirmed recording-session group. Phone examples are related development training data and provide no independent test result. Different frames from one video do not establish independence.

All 84 candidate images receive an AI review decision. Twenty-five MERL check frames are complete enough for product scoring, containing 25 product boxes, including 19 small appearances (box area at most 1600 native pixels squared). The other 15 check candidates remain excluded. The 25 targets are correlated appearances, not necessarily 25 independent product instances or interaction events. The reserved set includes six negative frames and has not been run through a model.

Eighteen new MERL training frames are usable, with ten product boxes and twelve negative frames. Ten phone crops are usable, with ten product boxes and three negatives. Thirty-one candidate images across both domains remain excluded because of ambiguous packet counts, shelf/hand overlap, blur, or clipping. Excluded images do not become negatives. No hidden package extent, physical contact, ownership, pickup, return, or concealment is inferred.

Labels cover the full visible wrapper, with one box per distinguishable package. Separate packets remain separate even when close together. Printed regions do not become extra objects. Fingers, watches, clothing, backpacks, stationary shelf stock and fixtures are background for this class. An object outside a runtime crop is not supervised inside it. Unknown count or scope excludes the whole product class on that crop/frame.

## Exports

The two domains have separate product-only exports under `data/retail/detector_data_expansion_v1/`. MERL retains the 61 audited v2 training frames plus 18 additions: 79 images and 69 boxes, including 23 negative images. Phone retains the 79 v4 training crops plus ten additions: 89 images and 97 boxes, including 23 negatives. Existing old check sets are not added as training data.

Class 0 is `handled_product` in both exports. These are **product-only** labels; they cannot supervise the existing two-class hand/product head without an explicit adaptation. No new hand completeness is claimed. Exporting unannotated hands as absent from a two-class target would introduce false negatives, so this stage does not do that. The existing joint annotations remain available unchanged for future joint or masked-loss training.

Each `fit_only.yaml` aliases validation to training and does not reference the reserved checks. Its trainer metrics would be fit diagnostics only. The MERL `reserved_check` image/label folders and hash reservation exist for a subsequent frozen experiment, not iterative model/threshold selection. The phone domain has no new independent validation folder.

## Next experiment contract

Before training, freeze architecture/class adaptation, full-frame versus crop policy, learning settings, checkpoint choice and confidence/NMS/merge settings. Train the camera domains separately. Never feed this single-class export directly into a two-class experiment and interpret the missing hand labels as background. Compare each candidate with its appropriate domain baseline at fixed IoU 0.5. Report MERL product matches, misses, false boxes, small-product matches, per-subject scores and negative-frame false positives separately. Do not pool phone development scores with the reserved MERL check set. Score the new MERL cohort only after the settings and final checkpoint are frozen.

There is no automatic model promotion in this data stage. Hand/contact/action recognition remains unresolved. A later training result can fail; this data preparation does not claim improved accuracy.

## Inspect and reproduce

Review `outputs/detector_data_expansion_v1/index.html`, `error_audit.json`, `reservation.json`, and `verification.json`. The persistent label source is `scripts/annotations/detector_data_expansion_v1.json`; the export manifest records image/label hashes and original source/crop provenance.

```bash
# Preparation and build refuse to overwrite existing outputs.
.venv/bin/python scripts/prepare_detector_data_expansion_v1.py
.venv/bin/python scripts/build_detector_data_expansion_v1.py
.venv/bin/python scripts/verify_detector_data_expansion_v1.py
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
```

Verification reproduces all 84 new images byte-for-byte from sequentially decoded source video, confirms actual phone runtime windows, validates all exported YOLO label coordinates and frozen hashes, excludes incomplete classes, checks whole-subject separation and original input preservation, and replays the historical error counts. It verifies provenance and implementation, not the visual correctness of provisional AI boxes.

## Completed verification

All 127 tests passed. Verification reproduced all 84 new raw samples from source, checked 193 exported image/label pairs, replayed historical error counts, and verified all three existing joint/phone candidate checkpoints against their historical SHA256 values. There are no predictions on the new reserved MERL set and no model was retrained in this stage.
