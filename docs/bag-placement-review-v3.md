# Local product-to-personal-bag review prototype — 2026-11-11

The final development video is [review-alert.mp4](../outputs/bag_placement_review_v3/review-alert.mp4). It follows the visible packet, shows a separate personal-bag box and generates one **possible bag-placement review cue at 8.875 seconds**, with a red banner and three short tones. The earlier basket placement has no review cue. Hidden products are not drawn inside the bag.

This is a local recorded-video prototype. The website worker and its current v2 profile remain unchanged; this change does not activate live alarms or external notifications. Existing website sound controls continue to apply to the results its current model generates. The local candidate has no verified insertion/theft label, calibrated event probability, or independent operational accuracy claim.

## What changed

1. A fixed 20-epoch product correction trial used 177 native 480px crops, including 64 negative crops. Sixty-one crops came from 21 AI-reviewed frames of the newly supplied `1000058582.mp4`; the remaining 116 preserve the prior correction dataset. Shelf stock, products resting in the basket, empty hands and handles are not held-product targets. Five uncertain source moments were excluded. The original MP4 remains byte-identical, but it is now consumed development/training footage and cannot be an independent future test.
2. Directly replacing the current product model improved the packet but failed consumed regression checks, including a hand false positive. That replacement was rejected. The accepted **local development** mode preserves the current detector and admits only separate supplemental proposals with confidence at least 0.65. Its seven existing object-check panels retain the same matches and false-box totals as the current model. These are related, previously consumed AI references, not independent accuracy.
3. Fresh YOLO11n bag inference uses person and lower-body crops. A bag mostly contained within a basket is suppressed even if its ordinary IoU is small. Head regions are excluded from this worn/carried-bag search. This is a limited scope, not a complete bag-category detector.
4. Short optical-flow continuation requires forward/backward feature agreement, RANSAC inliers and compatible appearance. Flow boxes have tracking provenance, never a newly invented detector score. Missing objects receive no filled box. Short identity memory can link a fresh observation after a brief gap without drawing through that gap.
5. The candidate rule requires an observed held product outside a stable bag, repeated product-box contact with the upper bag region, subsequent product loss while person/bag/wrist remain visible, and wrist withdrawal. Box contact handles a long packet whose tip reaches the opening before its centre. Basket contacts, ambiguous people, missing wrists/bags and unsupported flow cannot qualify. The cue is inferred from this sequence; no runtime annotation boxes or alarm timestamps are supplied.
6. The final renderer separates product and bag labels and draws a red **review alert** from the inferred frame. A separate export mixes short tones at that same inferred time. No model was trained to determine intent or theft.

## Evidence and limits

`outputs/bag_placement_review_v3/verification.json` checks the original and output hashes, all 240 exported frames, model/candidate input fingerprints, 20 completed epochs, dataset image/label hashes, all seven consumed object panels and six complete existing-video replays. The six old recordings contain 7,474 normalized frames and generate no additional review cues. Their complete event truth is unknown, so this is not a measured false-alarm rate or event recall.

All 261 Python tests passed. Six browser checks confirm native dimensions, actual playback, decoded audio, playback to the end and no runtime exceptions. Audio analysis confirms the encoded 740/880 Hz tones at the inferred event and no added tone before it; physical speakers were not tested. The red banner appears only on frames 213–239. The source's requested scenario is not treated as ground truth.

The prototype was developed using this clip and consumed historical checks. Positive performance on unseen store footage remains unmeasured. Keep staff review in the loop and retain the distinction between an experimental review cue and a validated security alarm. Further evidence can come from permitted public or supplied footage; no new user-made recording is required as a prerequisite.

## Reproduction

The original current-model run is preserved under `outputs/test_1000058582_20261111`. The new dataset and training plan are `data/retail/bag_entry_products_v3` and `outputs/experiments/bag_entry_products_v3`. Scripts refuse to overwrite completed experiments.

```bash
.venv/bin/python scripts/train_bag_entry_products_v3.py prepare
.venv/bin/python scripts/train_bag_entry_products_v3.py train
.venv/bin/python scripts/check_product_rescue_v3.py
.venv/bin/python scripts/run_bag_placement_candidate_v3.py --baseline outputs/test_1000058582_20261111 --output outputs/bag_placement_candidate_v3/rescue_tracked --product-weight outputs/experiments/bag_entry_products_v3/training/weights/last.pt --product-mode rescue
.venv/bin/python outputs/bag_placement_candidate_v3/run_existing_checks.py
.venv/bin/python scripts/render_bag_review_demo_v3.py
.venv/bin/python scripts/render_bag_review_alarm.py outputs/bag_placement_review_v3
.venv/bin/python scripts/verify_bag_review_v3.py
```

Failed exploratory attempts remain under `outputs/bag_placement_candidate_v3`, with their observations, plans and decisions. The final verification covers the final rescue/tracking policy, not the reproducibility of superseded script versions. Confidence scores and frame-box totals must not be presented as unique product counts or accuracy percentages.
