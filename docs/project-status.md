# Current project status

The runnable development baseline detects people and held-product candidates and tracks each separately. Use outputs/project_status/index.html as the single review entry point. This is a prototype, not a completed theft/placement recognition system.

The website supports [private processing of uploaded recordings](recorded-video-upload.md), with real progress, per-recording detections and downloadable annotated MP4/JSON. It uses the corrected demonstration product checkpoint and experimental basket checkpoint alongside YOLO11n people. A user service on this computer performs processing; power and an active login are required. This workflow is separate from the pinned V4 baseline below and does not establish independent accuracy. Live camera input remains preview only.

A separate [website demonstration](sigmoix-demo-website.md) presents the supplied `Test.mp4`, recorded overlays, confidence filters, provisional sample precision/recall and a twenty-second presentation video. The [hand/handle correction](hand-handle-correction.md) removes the initial empty-hand product boxes and recovers one of two clear product references. It passes the fixed historical regression checks. Product and basket layers remain experimental; the website correction does not change the pinned phone baseline or establish independent accuracy.

The website also includes [recorded bag/pocket interaction review](placement-review-v1.md): conservative temporal proposals, optional bag review sounds, evidence clips and persisted reviewer notes. Pocket regions remain uncertain and silent. The [latest six-recording development audit](../outputs/placement_validation_v2/index.html) covers 7,474 normalized frames and 24 sampled AI review cases. It produced zero proposals, with missing personal-bag detections in two clips. Independent event precision/recall, false alerts/hour and delay remain unmeasured; the AI observations do not establish positive insertion truth or complete human review. Live alerts and verified concealment remain unfinished.

The subsequent [local bag-placement review prototype](bag-placement-review-v3.md), developed on supplied `1000058582.mp4`, adds person-crop bag inference, a fixed supplemental product checkpoint, image-supported tracks and sequence-based review cues. Its final [ten-second development video](../outputs/bag_placement_review_v3/review-alert.mp4) shows a product/bag overlay and a visual/audible cue at 8.875 seconds, with no cue during the earlier basket placement. The clip contributed training crops, so this is development fit rather than an independent test. All seven consumed object-check panels are preserved; six existing recordings produce no additional cues. The website/live configuration remains unchanged, and operational alert reliability is unmeasured.

The audit found and repaired a short-audio export truncation: IMG_1470 now retains all 1,110 frames. Short, long and absent audio regression checks pass, and a fresh private website upload verified the installed repair and protected downloads. All 200 Python tests pass. The frozen weights and temporal policy were unchanged; no operational alarm was enabled.

The subsequent [personal-bag detector work](../outputs/personal_bags_v2/index.html) prepared 147 development images with 207 bag boxes and completed two fixed 20-epoch trials. The corrected candidate recovers all 16 table-bag targets in sampled training moments and matches 53/56 phone targets overall, but adds raw false bag boxes on Test.mp4, degrades on new public photos and boxes the shopper's head in four sampled full-video observations. Both candidates failed their frozen acceptance checks. The website model and temporal policy remain unchanged. Two complete comparison exports retain 2,389 frames, and all 213 Python tests pass. The labels remain AI-reviewed or inherited public annotations; separate reviewed store sessions and positive insertion truth are still missing.

## Run the pinned baseline

From the project directory:

```bash
.venv/bin/python scripts/run_current_baseline.py --check
.venv/bin/python scripts/run_current_baseline.py --source-name IMG_1467.MOV
```

Omit --source-name to process all five registered phone recordings. This wrapper pins V4 weights and checks both model hashes. It invokes the existing full-video pipeline at person input640, product input480, confidence0.25, NMS0.5, no cached windows. Baskets remain disabled. Existing historical model-pointer files are preserved. Every run writes a new output directory and verifies output decoding/CSV structure.

The preserved V4 full-video run contains9,034 decoded frames across all five phone videos. It is related development footage. Source container frame declarations can differ from decoded totals; see each original summary. Video playback is silent at nominal source FPS and timestamps are approximate.

## Completed local work

The interrupted overlap experiment was repaired and completed as a separate20-epoch candidate. It matched36/36 two-product references on the revised development subset, but raised overall false detections from2 to3 and lost one existing regression match. Its fixed gate failed, so V4 remains the baseline. Complete labels, decisions, reports, comparisons and verification are in outputs/experiments/held_product_overlap_v3. This experiment includes training-fit moments and consumed related checks; it is not independent accuracy.

All155 tests passed. Verification checks87 training image/label pairs,20 completed epochs,actual frozen inputs and models,and score reproduction for48 revised comparison moments. The baseline launcher has tests for hash rejection, unsupported basket activation, check-only operation and correct source/model delegation.

## Remaining project requirements

- Improve held-product separation without regressing other products; current training iterations have not passed the full gate.
- Independently review provisional AI product labels, especially occlusion and shelf-contact ambiguities.
- Evaluate separate recording sessions; the five phone videos still share one unconfirmed session group. Main MERL evidence remains available in its historical reports; its reserved subjects35–41 are untouched by this phone-only work.
- For ownership and placement recognition, obtain independently reviewed person/product/container relationships and complete temporal event references. Separate track IDs, geometric proximity and experimental review proposals do not establish ownership or insertion.
- Validate bag/pocket events on separate recording sessions with visible positives and ordinary handling. The prepared AI review queue leaves human decisions blank; operational concealment alerts remain unvalidated.
- The pinned phone baseline keeps baskets disabled. The website uses a separate experimental basket detector; its inclusion does not establish independent basket accuracy.

Code preparation and repeated model training cannot replace actual recordings or independent human review. The remaining requirements prevent an honest claim of a completed final system. Further development should use new evidence rather than repeatedly select candidates on the same consumed check panels.
