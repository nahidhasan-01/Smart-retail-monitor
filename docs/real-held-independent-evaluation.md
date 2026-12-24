# Independent evaluation of the real held-product models

Preparation is complete. Actual independent evaluation is waiting for new recordings. The only real clips found in the project and Downloads are IMG_1467–IMG_1471; all five contributed to development. Renaming, transcoding or selecting other frames from them does not make an independent test.

The [frozen plan](../outputs/real_held_independent_evaluation/plan.json) records both held-product model checksums, the person model and runner checksums, thresholds, sampling, metrics, exclusions and comparison criteria. Nothing was retrained or promoted. The [current intake status](../outputs/real_held_independent_evaluation/status.json) lists the six missing recordings.

## Record the reserved sessions

Use six separately recorded sessions, approximately 2–3 minutes each, at the intended camera position. Keep original files. Do not divide one session into several test sessions. Include different performers and product instances where practical, while retaining representative shelf backgrounds.

| Original video path | Coverage |
|---|---|
| `data/raw/HEVAL01.MOV` | Single held products and ordinary empty-hand movements |
| `data/raw/HEVAL02.MOV` | Two products, overlapping packets, separate hands |
| `data/raw/HEVAL03.MOV` | Crouching, partially occluded hands and products |
| `data/raw/HEVAL04.MOV` | Walking past stocked shelves and tables/chairs |
| `data/raw/HEVAL05.MOV` | Small items, different distances and orientations |
| `data/raw/HEVAL06.MOV` | Mixed positives, empty hands and stocked-shelf negatives |

Fill [the session manifest](../data/raw/real_held_evaluation_sessions.csv) with the actual filenames, recording-session identifiers, performer/camera identifiers and recording dates. Set `independent_of_development` to `yes` only when those recordings did not contribute to training, label correction, threshold selection or earlier model comparisons. These factual fields cannot be filled honestly by the software before recording. Repeated takes from one session remain one group.

## Intake and prediction-free frame preparation

Run from the project directory:

```bash
.venv/bin/python scripts/prepare_real_held_evaluation.py
.venv/bin/python scripts/prepare_real_held_evaluation.py --prepare
```

The first command reports missing recordings, missing provenance and identical-file leakage. Checksums cannot detect every transcode or certify the truth of session metadata. The second requires all reserved files to pass intake, verifies frozen model/code checksums, sequentially decodes every input, and extracts 24 evenly spaced full frames per session. It preserves raw videos and refuses to overwrite an existing prepared evaluation. Container-versus-decoder frame counts are recorded separately; timestamps remain approximate.

The resulting `outputs/real_held_independent_evaluation/prepared/annotations.json` starts with **pending** labels, not empty negative labels. Images contain no prediction overlays. Annotate every distinguishable visible held product in the full frame, including products outside person search windows. Shelf stock is background for this target. Label visible people separately. Record actual review identity/kind and explicitly mark uncertain frames; no human verification is implied by AI review. Empty hands can be reviewed negatives, but unseen or occluded products must not be invented.

## Subsequent scoring

Once recordings and reviewed labels exist, run both frozen models using the same baseline person search: person input 640, held-product input 480, confidence 0.25, global NMS IoU 0.5, no cached windows. Score one-to-one at IoU 0.5. Report per-session and pooled TP/FP/FN, negative-frame false boxes, scenario coverage, person recall and product misses inside versus outside the search windows. Tracking correctness and ownership need separate labels and metrics.

The frozen comparison gate requires no decrease in pooled product recall and no increase in false boxes, with at least one improvement. Passing is evidence for this model comparison, not a guarantee of deployment readiness. Publish failures and exclusions. Once evaluation results guide further tuning, these sessions are consumed for development and a fresh independent set is needed.

No independent score or completed scoring run has been generated: the recordings and labels do not yet exist. The available work in this stage is the frozen protocol, intake audit, deterministic raw-frame preparation and leakage checks.
