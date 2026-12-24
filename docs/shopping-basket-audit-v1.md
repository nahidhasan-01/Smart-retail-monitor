# Shopping-basket annotation audit v1

All83 imported images were reviewed by AI, using whole-image contact sheets and native-resolution inspection for flagged cases. The original imported dataset, source archive and labels remain unchanged. This is provisional AI curation, not human certification.

The target is a rigid shopping carry basket, with visible body and carry handles. A basket may be carried, resting at checkout or on the floor. Fixed shopping-cart compartments and child seats, handbags, flexible insulated shopping bags, crates and fixtures are outside the class. Ambiguous rolling containers, heavily occluded crowds and nested stacks are excluded as whole images, never exported as empty background.

## Changes

Seven retained images have corrected boxes or class labels. Six were reboxed to the visible basket and handle extent, excluding protruding groceries or unrelated background; the seventh had a false basket label removed from a fixed cart/child-seat compartment. Nine images were excluded because of uncertain instance counts/scope, a handbag mislabel mixed with occluded baskets, or near duplication.

Image46 is a recompressed near-copy of test image1. It was visually confirmed and has perceptual-hash distance2; the training copy is excluded. A second conservative stock-photo group, images10/68, is kept entirely in validation by moving image10 from training. This grouping uses related image composition/background, not person-identity recognition or a claim of exact duplication. Another conservative photo group14/56 remains entirely in training.

A whole-source perceptual-hash scan produced only the46/1 candidate at distance<=10. This does not prove that all related crops, stock-photo sessions or near duplicates are detected. Source web-image splits must not be described as independent store-camera evaluation.

## Curated data

| Split | Images | Basket boxes | Negative images |
|---|---:|---:|---:|
| Training |46|28|23|
| Validation |18|11|7|
| Test |10|7|4|

Total:74 retained images,46 basket boxes. Dataset: `data/retail/shopping_baskets_audit_v1`. The single class remains `shopping_basket`. These labels do not supervise people or products. Validation/test images have not been scored by a basket model in this stage. No training or default model replacement was performed.

All151 tests passed. Verification replayed every exported box and label, all83 review decisions and source image/label hashes, source archive preservation, exact-image/group separation, the near-duplicate candidate scan and gallery links. Model accuracy is not measured by these checks.

## Artifacts

- Persistent review decisions: `scripts/annotations/shopping_baskets_audit_v1.json`
- Gallery: `outputs/basket_annotation_audit_v1/index.html`
- Integrity results: `outputs/basket_annotation_audit_v1/verification.json`
- Frozen dataset hashes: `outputs/basket_annotation_audit_v1/reservation.json`

```bash
# Builder refuses to overwrite an existing curated version.
.venv/bin/python scripts/build_shopping_baskets_audit_v1.py
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/verify_shopping_baskets_audit_v1.py
```

This small set can support an initial basket-detector experiment. It does not establish performance on the user's store camera or recognize product placement in baskets. A later experiment should freeze settings and checkpoint selection before evaluation, retain negative cart examples, and report results as development evidence.
