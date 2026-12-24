# Rebalanced overlap experiment v3

The V4 baseline is retained. V3 of this overlap experiment trained a separate candidate for 20 fixed epochs at input480, batch4, seed42, AdamW learning rate0.00015, using last.pt only. It starts from V4, not the failed V2 candidate. Thresholds/search/matching are unchanged from V2.

The 83-image corrected V2 set was retained. Raw center and +/-15-frame crops were inspected for previous missed moments54,75 and regression119. Four clear neighboring crops were added with seven individual-product boxes:54-15,75-15,75+15 and119-15. The jar contacting the shelf at54+15 and the uncertain pickup at119+15 were not used. The new training set contains87 images and99 boxes. Exact runtime/regression check frames remain excluded, but nearby views and recording sessions overlap. All labels remain provisional AI review.

| Panel | V4 TP / FP / FN | Candidate TP / FP / FN |
|---|---|---|
| Revised48 development moments, includes training fit |61 / 2 / 3|64 / 3 / 0|
| Two-product subset,18 moments |34 / 1 / 2|36 / 1 / 0|
| Existing related runtime crops |4 / 1 / 0|4 / 0 / 0|
| Existing related regression crops |5 / 0 / 0|4 / 0 / 1|

The fixed gate required nondecreasing matches/nonincreasing false detections on revised/runtime/regression panels, plus a strict increase in two-product matches. It failed because revised false detections increase and a regression match is lost. All36 two-product references matching here is development/training-fit evidence, not proof that arbitrary overlapping items work. No thresholds/checkpoints were selected after scoring. Do not promote this candidate automatically.

The first interrupted setup was preserved under *_setup_failed. It had no trained checkpoint or frozen plan; the missing inherited runtime-review path was corrected before the completed run. Derived Ultralytics caches are excluded from actual frozen input hashes.

All155 tests passed, including four new pinned-baseline launcher tests. Verification checks87 actual training image/label pairs,20 epochs,input/checkpoint hashes,all48 revised raw-frame comparison scores,and gate replay. Baskets remain deferred; no ownership/action/alert recognition is added. MERL and reserved subjects35–41 were not used for this phone-only experiment.

Artifacts: outputs/experiments/held_product_overlap_v3/index.html and its plan/report/verification/decision files. The current baseline is configured explicitly in configs/current_phone_baseline.json and can be run through scripts/run_current_baseline.py.
