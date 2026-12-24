# Recorded-video bag and pocket review

Open the private Sigmoix website, select Pre-recorded Video, upload a recording and choose Run Analysis. New analyses include an Interaction review panel below the player. Older results need a new analysis for automatic proposals; manual notes remain available. The five-minute/1 GB upload limit and seven-day private result expiry still apply. Keep the project computer on and logged in so its worker can process uploads.

This is an experimental review feature, not validated automatic theft detection. A bag candidate may be proposed after a visible product stays near one wrist, enters a stable bag region across several observations, becomes unobserved, and the visible wrist withdraws while the person and bag remain visible. Wrist/hip movements can produce an uncertain pocket-region proposal. Hip landmarks do not identify an actual pocket opening. A disappearing box alone never satisfies the event sequence. Zero proposals does not establish that no placement happened.

## Reviewing a result

Each proposed moment shows a timestamp, anonymous person track ID, wrist, evidence and uncertainty. Jump to moment returns to the source player; Review evidence clip opens a private H.264 export with context before and after the sequence. Clips are bounded to 12 seconds and decoded before they are offered. Model confidence scores remain object-detection scores; no event probability or accuracy percentage is invented.

Sound for bag review candidates is opt-in, applies only during recorded-video playback, and sounds once per event in that result. Pocket-region proposals remain uncertain and never trigger that sound. Rewinding does not repeat the same alarm. Test sound is explicitly a test and creates no event. Hiding the page pauses review playback. These are staff review cues, not an operational alarm certification. No emails, external notifications or live camera inference were added.

Add review note labels a proposed event. Mark a moment also supports an event the detector missed. Enter start/end seconds, what is actually visible, reviewer name and evidence/uncertainty. Notes persist privately in D1, separately from model predictions. Export review notes includes source/model fingerprints, normalized video timing and provenance flags. Names and notes do not authenticate reviewer independence. Exported selective notes intentionally have complete_recording_reviewed=false and independently_verified=false.

## Models and fixed rules

configs/upload_inference_v2.json preserves the existing corrected held-product and experimental basket checkpoints and adds official YOLO11n-pose for current-frame wrists/hips. YOLO11n supplies person tracking and COCO backpack/handbag/suitcase candidates. Bag/pose observations are sampled every three normalized frames (8 Hz); product/person/basket detection remains per frame. Bag boxes overlapping basket boxes are suppressed. No custom bag or pocket insertion classifier was trained from nonexistent event labels.

scripts/placement_events_v1.py records the rule settings, visible-only continuity, wrist association, stable bag observations, contact/disappearance/withdrawal timing and cooldown. Ambiguous products/hands, overlapping people, person edges, missing wrists, lost bags, basket contacts and visible products after apparent release suppress proposals. These constraints trade recall for conservative review. Person/hand links are geometric evidence, not proven ownership. Rules are not a substitute for held-out event labels.

Every job verifies weight, postprocessor and policy hashes. Summaries record runner hash, model signature, event-policy hash, source/output hashes and diagnostic counters. New results contain events.json and any event-NNNN.mp4 evidence clips. The authenticated processor uploads only bounded manifest filenames. Browser downloads and review operations check job ownership, and writes check the Site origin. Expiry cleanup includes review notes and event clips. No uploaded recording is silently added to training data.

## Data and evaluation gap

The six supplied recordings were inventoried under data/retail/placement_events_v1/sources.csv, with contact sheets in outputs/placement_review_v1. The five phone videos have unconfirmed shared-session metadata and are development-only evidence; the supplied Test.mp4 has unconfirmed external provenance. Existing MERL action intervals and object boxes do not provide personal-bag/pocket insertion truth. No independent positive/negative event benchmark was found, and no event labels were fabricated.

The website's review workflow and human_reference_template.json support collecting that evidence. Record separate development and reserved sessions with the intended CCTV view. Include visible insertion into bags/pockets, basket placement, shelf return, empty hands in pockets, adjusting clothes, opening a bag without a product, body occlusion, crossing customers and overlapping products. Keep whole related sessions in one split. Pocket clips must show the opening and insertion clearly enough to annotate; otherwise mark uncertain.

After a named human reviews the complete recording, including missed events and negatives, evaluate with:

```bash
.venv/bin/python scripts/evaluate_placement_review.py path/to/events.json path/to/complete-human-reference.json --output outputs/placement_evaluation/results.json
```

The evaluator rejects mismatched source hashes, leaves metrics absent for incomplete or uncertain references, and matches bag proposals one-to-one at a frozen two-second timestamp tolerance. It reports precision/recall and false review proposals/hour. Reserved-session status and independence remain explicit; one report does not certify operational performance. Pocket-region proposals are not scored as confirmed pocket-placement alerts.

## Verification evidence

outputs/placement_review_v1 contains actual model runs on all 240 Test.mp4 frames and 1,390 IMG_1468.MOV frames, with full annotated export decoding. Neither run produced a qualifying placement proposal. This cannot measure event recall or establish a false-alarm rate without ground truth. The basket/bag display conflict was corrected and Test.mp4 reprocessed afterward.

The 14 temporal-rule tests use explicitly synthetic coordinates to exercise the ordered sequence and suppression cases. Four evaluator tests prevent incomplete references being scored and verify one-to-one matching. The full Python suite contains 191 passing tests. Twenty-five API tests cover prior upload/lease behavior plus event manifests, private clip downloads, review validation, ownership, edits and expiry cleanup.

The local browser suite covers the real empty-event result, named review entry, persistence/export, source switching, sound testing, once-only bag cues, silent uncertain pocket cues, evidence playback/resource cleanup, untrusted text and 320/390 pixel layouts. Positive UI fixtures are explicitly synthetic and are local-only; they are not video detections, event annotations or accuracy evidence. Evidence export was also exercised separately with synthetic intervals against a real decoded recording. Deployment verification is recorded after publication.

The final private Site URL is https://sigmoix-retail-demo.nhjoy2001.chatgpt.site. Sites returned this updated address for the same preserved project during publication; worker connection and allowed origin were updated, and the saved version was redeployed with environment revision 3. The persistent user worker is enabled and running. A real hosted upload of Test.mp4 was fully verified at 240 frames with event JSON, source/output fingerprints and protected downloads (`production_e2e/verification.json`). There were zero bag/pocket proposals and zero personal-bag boxes in this final sample; 39 conflicting basket/bag proposals were suppressed. This is functional evidence, not insertion-event accuracy.

All nine deployed-browser checks passed with zero runtime exceptions: updated worker availability, sample/result separation, actual empty-event review, protected playback, corrected basket display, manual-review form availability and 320/390 pixel layouts. The local suite includes 20 passing checks, including once-only sound and page-visibility handling; positive UI event fixtures were synthetic and local-only.

## Six-recording development audit — 2026-11-04

The [video review](../outputs/placement_validation_v2/index.html) covers all six supplied recordings, 7,474 normalized frames and 311.42 seconds. Its 24 AI observations include 15 ordinary-handling candidates, one basket-contact candidate and eight uncertain intervals. Sampling is explicitly incomplete and no case establishes human insertion ground truth. New event outputs were read after saving the cases; prior exposure for Test.mp4 and IMG_1468 is declared.

All six runs returned zero bag/pocket proposals. This is not a measured false-alarm rate or insertion recall. IMG_1470 and IMG_1471 have no personal-bag detections despite a bag-like object on the table in sampled raw views. The evaluator correctly rejects the AI observations as complete human references, leaving accuracy and latency null. The phone sessions remain unconfirmed and development-only; MERL labels do not supply the missing insertion truth. A [review queue](../data/retail/placement_validation_v1/human_review_queue.csv) provides blank human decisions without inventing reviewed events.

The audit also found an export defect: `-shortest` truncated IMG_1470 to 1,107 of 1,110 frames when audio ended early. Export now uses video duration, with real FFmpeg checks for short audio, long audio, absent audio and the actual clip. The processor was restarted with this repair; an actual hosted upload retained 1,110/1,110 frames, with source/model/runner hashes and protected downloads verified. The weights, thresholds and temporal policy were unchanged. Cached first-three runs retain their actual earlier runner hashes.

The full Python suite now has 200 passing tests, including export preservation and AI-reference rejection. The [audit](../outputs/placement_validation_v2/results.md) records reproducible inputs, external dataset search findings and the remaining need for separately recorded, fully reviewed positive/negative events. Public GIF samples were used for local inspection only and were not added to training or the website.

## Bag detector development — 2026-11-05

The [bag trials and comparison videos](../outputs/personal_bags_v2/index.html) contain two completed fixed training experiments and a 147-image/207-box dataset. New labels cover the previously missed table bag and worn backpacks; all related phone videos remain training/development only. Public replay spans backpacks, handbags and suitcases, and reviewed baskets supply explicit negatives. Model/input hashes and source exclusions are preserved.

V2 improves phone training fit from 9/56 to 53/56 matches and recovers all 16 selected table-bag targets, but fails the regression gate. Test.mp4 raw false bag boxes increase from three to six in six negative snapshots; new public-image matches fall from six to four with additional false boxes. The full replay also shows four head-as-bag errors. Neither candidate is deployed. The two comparison videos fully decode at 1,110 and 1,279 frames. They use actual new bag inference with aligned cached person/product/basket output; bag boxes held between samples are a display choice only.

Both local replays produce zero insertion proposals. These object-detector trials do not add independent insertion truth or validated alerts. Human review queues and a new-session intake template are prepared with decisions blank. The full Python suite now has 213 passing tests. The website configuration, original bag checkpoint and event policy remain unchanged.
