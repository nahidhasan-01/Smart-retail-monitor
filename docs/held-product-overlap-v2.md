# Held-product overlap correction experiment v2

Basket development remains deferred. A separate phone held-product candidate completed 20 fixed training epochs, warm-started from the preserved V4 checkpoint. It failed the frozen development gate, so V4 remains the baseline and all existing model pointers remain unchanged.

Raw crops from each of the five diagnosed misses were inspected at the center frame and 15 frames before/after. Moment 9 had a shelf packet mislabeled as held: the versioned reference now contains only the brown held packet. Moment 27 has uncertain held status for the lower package near shelf stock; moment 60 has uncertain per-item extents under heavy occlusion. Both were excluded from revised scoring and training rather than declared negatives. Original data and historical references are preserved. These corrections are AI review, not human certification.

Six neighboring crops were added: two single-product views near moment 9 and four two-product views near moments 28 and 31. Each visually distinguishable packet has its own box. The versioned training set has 83 crops and 92 boxes. Exact runtime/regression check frames were excluded from training. Nearby frames and recording sessions overlap, so these are related development checks, not independent accuracy.

| Panel | V4 TP / FP / FN | Candidate TP / FP / FN |
|---|---|---|
| Revised 48 development moments, includes training fit | 61 / 2 / 3 | 62 / 2 / 2 |
| Two-product subset: 18 moments, 36 references | 34 / 1 / 2 | 34 / 0 / 2 |
| Five related runtime crops | 4 / 1 / 0 | 4 / 0 / 0 |
| Ten related regression crops | 5 / 0 / 0 | 4 / 0 / 1 |
| Historical original 50 references, descriptive only | 64 / 1 / 5 | 66 / 3 / 3 |

The gate required nondecreasing matches and nonincreasing false detections in revised/runtime/regression panels, plus a strict increase in two-product matches. The candidate recovers the two targeted separated-hand misses at moments 28 and 31, but loses the matches at moments 54 and 75. Total two-product matches do not increase, and regression crop 119 also loses its match. Neither weights nor thresholds were adjusted after inspection.

Training: input 480, batch 4, seed 42, AdamW learning rate 0.0003, mosaic 0.25 closed for the last five epochs, 20 epochs, final last.pt only. Both models use identical stored person search windows, confidence 0.25, per-window NMS 0.5, global NMS 0.5 and one-to-one matching IoU 0.5. Trainer validation aliases training images; those metrics are training fit only and did not choose the checkpoint. Baskets, ownership, actions and tracking changes are outside this experiment.

The first report-writing attempt stopped when Ultralytics refreshed an inherited generated development.cache file. All actual images, labels and other frozen inputs matched. The original runner and plan are preserved. The recovery script verified that only the generated cache differed and replayed fixed inference to finish the report, without retraining, selecting another checkpoint or changing settings. These panels were already consumed development evidence; replay does not create fresh evaluation evidence.

Verification checks all 83 training image/label pairs, completed epochs, model and actual input hashes, gate replay, and prediction-score reproduction for all 48 revised raw-frame comparisons. All 151 existing tests passed. The raw source frames are decoded sequentially. Main MERL data and reserved subjects 35–41 remain untouched.

Open outputs/experiments/held_product_overlap_v2/index.html for the same-frame baseline/candidate comparisons, correction decisions, full report and verification. Candidate-only product weights must not replace the separate person detector. This experiment did not establish reliable detection of all overlapping products.
