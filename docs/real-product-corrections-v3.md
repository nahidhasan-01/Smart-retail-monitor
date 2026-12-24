# Real-store correction experiment V3

The correction work is complete: reviewed additional data, trained a separate model, reran all five videos, verified every decoded output frame, and compared fixed development checks. The candidate is preserved as an experiment. **The earlier pipeline remains the default reference because the candidate increased full-video false positives.**

Open [the results and video comparison](../outputs/real_product_corrections_result/index.html) or [the detailed report](../outputs/real_product_corrections_result/report.md). The [annotation gallery](../outputs/real_product_corrections/index.html) shows all correction decisions, including excluded views.

## Data and training

The V3 dataset contains 76 development crops, 86 held-product boxes and 18 negatives. It adds 26 reviewed correction crops to V2. Ten exact-frame regression crops are excluded from correction training. Eleven ambiguous candidates remain excluded. The source recordings and nearby frames overlap between development training and regression; this is not an independent test split. Annotations identify Codex as an AI reviewer, with no independent human verification.

Proposed negative crops were visually inspected. One contained an orange product and was labeled positive; another contained a blurred, cut-off held packet and was excluded. The retained negatives include stocked shelves, tablecloths, bags and chairs. Some 320-pixel negative crops were resized to 480 pixels; the original crop bounds and resize operation are recorded. This differs from runtime 480-pixel search context and helps explain why a crop-level improvement cannot guarantee full-video improvement.

The model was warm-started from the preserved baseline and trained for 20 fixed epochs at learning rate 0.0005. The final epoch checkpoint is used. Confidence 0.25, NMS IoU 0.5 and matching IoU 0.5 remain fixed. The trainer's validation path aliases training data for plumbing purposes only; the related regression panel is evaluated separately after training. No independent accuracy is claimed.

## Results

On the original 50 training crops, matched targets increased from 54/69 to 66/69, with eight false boxes in each run. On the ten related regression crops, target matches remained 4/5, with false boxes reduced from three to two; the false box on a negative crop disappeared. This passed the frozen crop-level development criteria.

The complete video pipeline tells a different story at the same 50 labeled moments: matches increased from 59/69 to 65/69, but false boxes increased from five to eight. Tablecloth/chair false positives and rice-fragment duplicates remain. Do not describe these failures as fixed.

The person/search experiment uses 960-pixel person inference and at most 15 frames of search-context memory. Cached context never creates a person detection, draws an invented person box, or establishes ownership. Raw person inference covers five of six selected crouching checks versus three at 640 pixels; the full search pipeline covers the defined lower-body proxy in six versus three. These are selected development cases, not full-dataset recall. Camera movement can make cached windows drift.

A two-by-two diagnostic isolates model versus search context at the original 50 moments:

| Product model | Search windows | Matched targets | False boxes | Missed targets |
|---|---|---:|---:|---:|
| Baseline | Baseline | 59 | 5 | 10 |
| Baseline | Expanded | 57 | 10 | 12 |
| Candidate | Baseline | 63 | 7 | 6 |
| Candidate | Expanded | 65 | 8 | 4 |

These are training/development diagnostics against AI labels. They demonstrate a recall/false-positive tradeoff, not reliable generalization. Baseline combinations reproduce the stored full-run results.

## Artifacts and commands

- Baseline model: `outputs/experiments/real_held_products_45d48dfc/training/weights/last.pt`.
- Candidate model: `outputs/experiments/real_held_products_corrections_v3/training/weights/last.pt`.
- Candidate full videos: `outputs/real_store_video_runs/run_921a86c5`.
- Baseline full videos: `outputs/real_store_video_runs/run_f6dc8e98`.
- Frozen experiment plan and model comparison: `outputs/experiments/real_held_products_corrections_v3`.
- Full pipeline comparison and isolated diagnostics: `outputs/real_product_corrections_result`.
- Default-reference decision: `outputs/real_product_corrections_result/decision.json`.

```bash
.venv/bin/python scripts/run_real_store_videos.py --model outputs/experiments/real_held_products_corrections_v3/training/weights/last.pt --person-imgsz 960 --crop-memory-frames 15
.venv/bin/python scripts/compare_real_product_corrections.py --baseline-run outputs/real_store_video_runs/run_f6dc8e98 --candidate-run outputs/real_store_video_runs/run_921a86c5
.venv/bin/python scripts/diagnose_real_product_ablation.py
```

Both full runs contain all 9,034 frames returned by sequential decoding, and every output frame was re-decoded. Detection coordinates, per-frame coverage, CSV counts, geometry and model hashes were checked. Source MOV reported/decoded count differences remain documented. Videos are silent constant-FPS outputs; precise action timing, ownership and placement recognition are not implemented.

Further work should review negatives in the exact runtime person-window context and audit overlapping-item labels before another experiment. Independent real sessions are still needed for reliable validation/testing. The current data does not support production accuracy claims.
