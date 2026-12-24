# Real-store product annotation pilot

The original IMG_1467–IMG_1471 MOV recordings remain in data/raw. This separate pilot contains eight sequentially decoded samples from each recording (40 total). Existing datasets and labels are unchanged.

## Review

Start one annotation server for this pilot:

```bash
.venv/bin/python scripts/products.py annotate --dataset data/retail/real_products_pilot --port 8766
```

Open http://127.0.0.1:8766. Draw product boxes and click **Save and mark reviewed**. All frames start unreviewed, with no label files. Do not mark frames reviewed without inspecting them.

Class 0 is `product`. Label tight visible extents of every distinguishable retail item, including shelf items and held items. Label separate items separately. Do not label people, hands, bags, shelves, or completely hidden products. Check the full-resolution image, particularly hands and lower shelves. Record ambiguous or indistinguishable items in review-notes.md in the dataset folder. Images with many indistinguishable shelf products need policy adjudication before training; do not silently treat these regions as reliable negatives. The first batch checks labeling feasibility and consistency, not production accuracy. It is sampled broadly; it does not claim balanced actions or confirmed negatives.

## Provenance and split readiness

frames.json stores original source, zero-based sequential decoded frame index, approximate nominal-FPS time, decoder-reported time, dimensions, boxes and review status. sources.json stores source SHA-256, reported and decoded frame counts, and unresolved session/performer metadata. Decoder times and nominal-FPS times are not verified presentation timestamps; reconcile MOV timestamp/count discrepancies before temporal action annotation.

All frames deliberately have split `pending` and a conservative shared group. No data.yaml is generated, so the existing training command cannot train this unsplit batch. Do not copy the same images into multiple splits. Confirm participant/session relationships first. All related takes and views from one session must stay together. If the five recordings share one session, use them as development data and record independent validation/test sessions. A different filename does not establish independence. Broaden the reviewed dataset before fitting a model; 40 frames are an initial feasibility batch.

After label review and session confirmation, build train/validation/test sets, validate all labels, then fine-tune and evaluate. Model outputs are annotation suggestions only and must not be marked as human ground truth automatically. Product detection needs to work before adding person/product association or temporal placement recognition. A visible bag or backpack does not prove product insertion.
