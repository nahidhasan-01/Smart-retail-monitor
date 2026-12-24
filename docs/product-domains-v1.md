# Separate-domain product detector experiment v1

Trained two separately versioned product-only detectors using the expanded labels and fixed final checkpoints. Current defaults and previous models remain unchanged.

## MERL reserved comparison

| Model | TP | FP | FN | Small products matched | Negative-frame false boxes |
|---|---:|---:|---:|---:|---:|
| baseline | 15 | 11 | 10 | 10/19 | 3 |
| candidate | 16 | 9 | 9 | 11/19 | 2 |

Fixed MERL gate passed: **False**. It requires nondecreasing TP, nonincreasing FP, a strict improvement in one, no decrease in small matches, no increase in negative-frame FP, and no TP/FP regression in any check subject.

The check comprises25 images from subjects4/13/17/19,25 provisional AI product references including19 small appearances and6 negative frames. All sessions of these subjects were excluded from training. These checks were scored once after the evaluation runner and final checkpoints were frozen. They are now consumed development checks and must not be reused as fresh final evidence. Same-camera footage and AI references do not establish independent human-verified accuracy.

| Subject | Baseline TP/FP/FN | Candidate TP/FP/FN |
|---|---|---|
| 13 | 1/6/5 | 2/2/4 |
| 17 | 2/3/1 | 2/4/1 |
| 19 | 3/2/1 | 3/2/1 |
| 4 | 9/0/3 | 9/1/3 |

## Phone related-development comparison

| Panel | Baseline TP/FP/FN | Candidate TP/FP/FN |
|---|---|---|
| Five runtime crops, related check | 4/1/0 | 4/0/0 |
| Ten related regression crops | 5/0/0 | 4/2/1 |
| Original50 runtime moments, TRAINING FIT ONLY | 64/1/5 | 69/5/0 |

Fixed phone gate passed: **False**. Both related check panels must avoid losing matches or gaining false boxes, with a strict improvement on at least one panel. Original50 training-fit runtime counts must also avoid regression.

All five phone videos remain one unconfirmed recording-session group. Exact runtime/regression check frames are excluded from training, but nearby frames and the same recordings remain present. The runtime panel includes overlapping windows of the same packets, so appearances are not independent products. Original50 includes training moments and is never presented as validation accuracy. No new independent phone footage was evaluated.

## Training and frozen inference

MERL:375 full-frame/crop training images derived only from79 reviewed full training frames,20 epochs,960 input,batch4,seed42,AdamW learning rate0.0003,no mosaic. Any crop intersecting a product without fully containing its labeled extent was rejected as a whole. Phone:89 reviewed480x480 crops,20 epochs,input480,batch4,seed42,AdamW learning rate0.0003,mosaic0.25. Validation paths alias training; trainer metrics are fit-only and did not choose thresholds/checkpoints. Both use last.pt from the final epoch.

The frozen plan initially described the MERL final classification output as reinitialized. Inspection and tensor replay showed the installed library instead remaps classification rows by class name: sourceclass1 handled_product becomes targetclass0 handled_product across all six final classification tensors. This is recorded in class_transfer_audit.json without changing the original plan or training run. Oldclass0 visible_hand is not reused as product output. Compatible backbone/neck/box/head layers transfer. The phone single-class model retains the same held/handled product semantic target.

Both MERL weights use the same full-frame plus four512-pixel crop passes at960 input,confidence0.25,modelNMS0.45,mergeIoU0.45,internal-edge margin2pixels. The baseline selects its original productclass1; the single-class candidate selects class0; both map only actual products to the canonical merger class. The adapter reproduced the prior consumed crop-trial product counts exactly(5TP/5FP/2FN). Full-frame-only diagnostic scores are also retained in report.json.

Phone evaluation preserves the historical person-search windows,480 product input,confidence0.25,NMS0.5 and existing global merge for the original50 moments. No person model or search-policy changes are mixed into the comparison. Strict greedy one-to-one matching IoU0.5 is unchanged throughout.

This experiment changes the MERL output head, data, and training distribution together. It is not an isolated measurement of data expansion alone. No thresholds, labels, architecture settings or checkpoint choice were adjusted after seeing the reserved results.

## Videos, scope and verification

The gallery includes four MERL and two phone side-by-side clips. Five clips contain91frames; IMG_1471 contains62frames because the requested diagnostic window extended beyond its verified source end. The original render attempt and code were preserved, and only the visualization window was trimmed; frozen scored evaluations were unchanged. Left: preserved baseline product predictions. Right: candidate product predictions. Phone uses actual historical runtime windows. Videos are silent diagnostic excerpts at30FPS display; exact phone timing is not established. JPEG-scored review images and raw-video predictions can differ slightly because of compression. These clips do not add scored ground truth.

Candidates output products only. No hand, ownership, pickup/return, contact, release, concealment or alert recognition is inferred. No model was promoted automatically. Subjects35–41 remain untouched.

All135 unit tests passed. Verification checked all derived training labels and images, frozen hashes and checkpoint names,20 epochs per model,subject separation,class-row transfer,score/gate replay,and full decoding/export coverage for517comparison frames. These are integrity checks, not certification of AI annotations.

## Reproduce

```bash
.venv/bin/python scripts/train_product_domains_v1.py prepare
.venv/bin/python scripts/train_product_domains_v1.py merl
.venv/bin/python scripts/train_product_domains_v1.py phone
.venv/bin/python scripts/audit_product_domain_transfer_v1.py
.venv/bin/python scripts/evaluate_product_domains_v1.py freeze
.venv/bin/python scripts/evaluate_product_domains_v1.py evaluate
.venv/bin/python scripts/render_product_domains_v1.py
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/verify_product_domains_v1.py
.venv/bin/python scripts/finalize_product_domains_v1.py
```

Preparation and evaluation refuse silent overwrites/repeated reserved scoring. Historical artifacts remain available; the current cohort is not fresh for a future experiment.
