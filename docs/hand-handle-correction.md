# Hand and basket-handle correction

The Test.mp4 demo's early green product boxes were genuine V4 model false positives on the empty hand and basket-handle region. The two missed carton references were fully inside the saved person search windows, so crop coverage did not explain those misses. A separate paused-preview issue used a frame72 poster with time0 overlays; the updated poster uses source frame0.

## Corrected data and training

`scripts/annotations/test_hand_handle_corrections_v1.json` records provisional AI review of 24 original frames, without detector overlays. Of20 training candidates, six contain clear held products, ten contain no separately held product, and four are uncertain and excluded. Three additional empty-hand frames are development checks; another ambiguous cap-contact frame is excluded. Hands, handles, stocked shelves and released basket contents remain background for `held_product`.

`data/retail/hand_handle_correction_v1` combines87 corrected historical phone crops with29 new native480px person-window crops:116 images,111 boxes and37 negative crops. The12 new box appearances represent six unique positive frames across overlapping windows; they are not12 independent objects. All14 exact Test check frames are absent from training. Nearby frames and recording sessions overlap, so these are consumed development checks.

The candidate warm-started from preserved V4 and completed20 fixed epochs with final `last.pt` only, input480, batch4, seed42 and AdamW learning rate0.00015. No threshold or checkpoint sweep was used. Trainer validation aliases training and measures fit only. The training run and its frozen inputs are in `outputs/experiments/hand_handle_correction_v1`.

The first candidate improved Test but failed the overall gate by creating one lower-confidence packet fragment inside a correctly detected packet in the historical runtime check. Its failed report is preserved.

## Separate duplicate-fragment experiment

`outputs/experiments/hand_handle_correction_v2` freezes one geometric postprocessing hypothesis, with no additional training. In each480px result, a smaller same-class box is removed only when at least98% of its area lies inside another box, its area is at most half the outer box, and the outer confidence exceeds it by at least0.25. The rule runs after local model NMS and before global NMS. Confidence cutoff0.25 and global NMS IoU0.5 remain unchanged.

This removes the single new packet fragment. A real small item projected inside a larger box can also satisfy the rule: reliability for such overlapping items remains unmeasured. Fourteen tests cover geometric guardrails and input validity; they do not establish detection accuracy.

| Fixed development panel | Original V4 TP/FP/FN | Corrected model plus filter TP/FP/FN |
| --- | ---: | ---: |
| Test:10 accepted product frames from14 reviewed |0/3/2|1/0/1|
| Revised historical phone panel |61/2/3|63/2/1|
| Historical runtime crops |4/1/0|4/1/0|
| Historical regression crops |5/0/0|5/0/0|

All seven frozen requirements passed. Independent replay checked464 frozen inputs and417 traced crop results across unfiltered V4, the corrected pipeline, and diagnostic filtered V4. No boxes were removed by the filter in Test or the revised/regression panels. The improvement in Test comes from training corrections.

These panels are related AI-reviewed development evidence, including training-fit moments. They are not independent or human-verified accuracy. One of the two clear Test product references remains missed.

## Updated website demonstration

`outputs/sigmoix_hand_handle_demo_v2` contains a fresh full240-frame run and staged website assets. The first48 frames have zero product boxes, compared with29 previously. Across the clip, the corrected model produces69 held-product detection rows. Counts describe saved output, not distinct objects or exhaustive accuracy.

Person and basket predictions are exactly unchanged across all240 frames. The source, V4 weights, original reports and original published video exports are preserved. The pinned five-phone-video baseline remains V4; the website uses this explicitly experimental correction.

Browser checks verify playback, seeking, replay, class/threshold controls, the actual carton box at four seconds, updated sample metrics and mobile layout. Both H.264 exports fully decode: annotated240 frames/10seconds and presentation480 frames/20seconds. All169 tests passed.

The current website is https://sigmoix-retail-demo.nhjoy2001.chatgpt.site and remains owner-private. The product card reports100% precision and50% recall on its tiny consumed sample: one match, no false detections and one miss. These percentages must not be presented as production accuracy.

Reproduction scripts: `prepare_hand_handle_correction_v1.py`, `train_hand_handle_correction_v1.py`, `evaluate_hand_handle_correction_v2.py`, and `build_sigmoix_hand_handle_demo_v2.py`. Completed runs refuse overwrites. New recordings and independent review are needed to evaluate generalization and overlapping products beyond these checks.
