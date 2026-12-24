# Runtime-context correction experiment V4

The V3 correction candidate improved crop recall but increased false boxes in the runtime pipeline. V4 keeps the original person search (640 input, no cached windows) and changes only the held-product model.

The source videos and all earlier datasets, models and reports remain preserved. This experiment uses AI review, not human verification. The five recordings still share one unconfirmed recording-session group. No independent validation or test result is claimed.

## Reviewed runtime crops

Fifteen exact 480×480 search windows were extracted from the original baseline's logged proposals at six sequentially decoded source frames. Eight windows were retained: three new training crops and five related-footage development check crops. Seven ambiguous or unsuitable views were excluded. Source-frame separation prevents exact check frames entering training; nearby frames and recording sessions still overlap.

The new training crops show one held rice packet, an actual lower-body/table/chair search window without an identifiable visible held product, and a shopper with empty visible hands against shelf stock. The training set contains 79 crops and 87 boxes, including 20 negatives. Existing V3 labels were retained. The runtime checks contain four labeled packet appearances across two overlapping windows of the same frame, plus three negative windows. These four appearances represent two unique held packets, not four independent instances.

The rice packet labels cover each full visible packet rather than subregions. Stocked shelf products are background for the `held_product` target. Excluded views must not be treated as empty-handed examples.

Review decisions: `scripts/annotations/real_product_runtime_v4.json`. Exact windows and source provenance: `outputs/real_product_runtime_v4/candidates.json` and `provenance_verification.json`.

## Frozen experiment

`scripts/run_real_product_runtime_v4.py` freezes the input hashes and acceptance criteria before training. It warm starts from the original baseline, trains for 20 fixed epochs at input size 480 and uses `last.pt`. Confidence stays 0.25, NMS IoU 0.5, matching IoU 0.5. There is no threshold sweep or checkpoint selection on checks. The trainer's validation path aliases the training images; any trainer validation metrics measure training fit only.

The required gates are: no fewer true matches and no more false boxes on the original 50 moments; no fewer matches and strictly fewer false boxes on the runtime check panel; no fewer matches and no more false boxes on the previous ten-crop regression panel.

| Development check | Baseline TP / FP / FN | V4 TP / FP / FN |
|---|---|---|
| Original 50 moments, actual baseline windows with global NMS | 59 / 5 / 10 | 64 / 1 / 5 |
| Five reviewed runtime windows, scored individually | 2 / 5 / 2 | 4 / 1 / 0 |
| Previous ten related-footage regression crops | 4 / 3 / 1 | 5 / 0 / 0 |

The fixed gates passed. The remaining runtime-panel false box is a stocked shelf packet behind the shopper in IMG_1471 at frame 1580, window 13 (confidence approximately 0.37). The reviewed tablecloth window no longer emits a box, and both rice-packet windows have one box per held packet. This does not establish that tablecloth and duplicate errors are absent from all frames.

## Reproduce and inspect

- Validate exact decoded crops and current frozen training data: `.venv/bin/python scripts/prepare_real_product_runtime_v4.py`
- Inspect crop comparisons: `outputs/experiments/real_product_runtime_v4/index.html`
- Inspect complete model settings/results: experiment `plan.json` and `report.json`.
- Run all five original videos with the candidate: `.venv/bin/python scripts/run_real_store_videos.py --model outputs/experiments/real_product_runtime_v4/training/weights/last.pt --person-imgsz 640 --crop-memory-frames 0`

The full-video output is a development demonstration, with silent video and approximate frame/FPS timing. Structural output checks do not establish detection or tracking accuracy. Person misses, shelf false positives and ownership/action recognition remain unresolved. Collecting new recording sessions is still necessary for independent evaluation.

## Completed full-video verification

Run `outputs/real_store_video_runs/run_10d0c16e` processed all five videos and re-decoded all 9,034 output frames. Its exported detection CSVs reproduced the fixed original-50 result of 64 matches, one false box and five misses. The original default model pointer was preserved. The V4 experiment gallery links the full videos, comparison report and decision. All 23 existing unit tests passed; all 79 training image/label pairs, the 20 completed training epochs, frozen input hashes and all 15 source-window reproductions were verified.
