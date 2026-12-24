# MERL overhead-person detector development

This is a separate person-detector experiment for the overhead MERL camera. The selected MERL V5 product model and all preserved product observations remain unchanged. The real-video V4 product experiment is not used as the MERL product detector. Independent evaluation remains skipped at the user's request.

## Raw sampling and labels

39 raw full frames were sampled before person-model predictions: six from each training subject 10, 14, 20 and 26, and five from each development-check subject 32, 33 and 34. Samples use first takes, uniform relative positions and a frame-zero background candidate for training subjects. No takes from the check subjects are admitted to this person training set.

Codex visually reviewed all sampled raw frames. Thirty-five were retained: **20 training frames (19 person boxes and one empty scene)** and **15 check frames (15 person boxes)**. Three exposure flashes and one shoe-only frame-border sliver were excluded. Visible hands, limbs, footwear and body are included; hidden extents and carried product extents are not inferred. All annotations are AI-reviewed, not human verified. Sampling covers rotated bodies, reaching arms and frame-edge truncation; it does not establish crouching or crowded-scene coverage.

Open `outputs/merl_person_review_v1/index.html` for every retained label. The exact annotation decisions are in `scripts/annotations/merl_people_v1.json`; raw source/image hashes and frames are recorded in the candidates and dataset manifests. `scripts/validate_merl_people.py` verifies exact sequential decoding, image dimensions, labels, frozen hashes and subject separation. Subjects 35–41 remain untouched.

## Original frozen training experiment

`outputs/experiments/merl_people_v1/plan.json` freezes data, annotations, baseline checksum and the development gate before training. YOLO11n is fine-tuned for one `person` class for 30 fixed epochs, CPU, input 640, batch 4, seed42, AdamW lr0.001, mild geometric augmentation. The fixed `last.pt` is used; no checkpoint is selected on check images. The trainer's validation alias points back to the training images, so trainer metrics are training fit only.

At confidence0.25, NMS IoU0.7 and matching IoU0.5:

| Detector | Matched people | False boxes | Misses |
|---|---:|---:|---:|
| Original pretrained YOLO11n | 11 | 0 | 4 |
| Fine-tuned candidate | 14 | 3 | 1 |

The candidate **failed** the original gate because all three extra boxes were duplicate torso detections inside arm-inclusive person detections. The failed report and original predictions are preserved.

## Explicit development follow-up

A separate follow-up at `outputs/experiments/merl_people_v1_nms045` tests one tighter standard NMS setting (0.45) for both models; confidence and input size remain fixed. This setting was chosen after inspecting duplicate failures, so these subjects are consumed development checks, not an independent evaluation. No threshold sweep, new weights or hidden replacement of the original results occurred.

| Detector, NMS0.45 | Matched people | False boxes | Misses |
|---|---:|---:|---:|
| Original pretrained YOLO11n | 11 | 0 | 4 |
| Same fine-tuned candidate | 14 | 0 | 1 |

The follow-up gate passed, including no per-subject match loss. A supplemental frame100 review found border fragments in subjects32 and33; these were excluded from the proposed negative check rather than mislabeled empty. Subject34 frame100 is visibly empty, and both models returned zero detections there. One supplemental negative is insufficient to establish a background false-positive rate. Tightened NMS also needs future multi-person evaluation.

## Full-video association check

`scripts/run_merl_person_candidate.py` uses the candidate person model with NMS0.45 on all frames of first takes32–34. It reuses every preserved MERL V5 product observation with the same frame, box coordinates, confidence and track ID, checking them for exact value equality after export. Product training, thresholds and detection outputs do not change. The person tracker is reset per video.

Outputs go to `outputs/merl_person_association_v2/index.html`. Both detection and associated videos are re-decoded and checked for expected dimensions/counts. Actual full-run person detections are also scored at the 15 labeled moments, separately from direct-frame model checks. Historical full-run baseline person tracking used its original NMS setting; full-video comparisons therefore change the person weights and NMS together. Direct-frame follow-up compares both at the same NMS0.45 setting.

Links still express geometric and temporal proximity, not verified holding or ownership. More links do not prove more correct associations. The overhead camera may require different association geometry or hand/pose annotations; track ID switches and the remaining clipped-person miss are unresolved. No placement recognition is implemented.

An incomplete first full-video attempt is preserved in `outputs/merl_person_association_v2_incomplete`: a metadata-export error stopped it after the first detector render. The corrected run uses a separate output directory and verifies all final outputs. It does not alter the frozen training or NMS comparisons.

## Reproduction

```bash
.venv/bin/python scripts/validate_merl_people.py
.venv/bin/python -m unittest discover -s tests -v
```

Generation/training scripts refuse to overwrite versioned results. The new weights are experimental and explicitly selected by the candidate-run command; no existing model default is replaced.

## Completed full-run result

All 12,050 frames across subjects32–34 were processed and verified. The actual tracked person output at the 15 reviewed moments improved from baseline10 matches/0 false boxes/5 misses to candidate14 matches/0 false boxes/1 miss. This differs from direct-frame baseline11/15 because tracking can remove detections. All 6,738 product observations remained value-identical. Supported association observations increased from1,403 to1,770; this is not association accuracy. All 51 tests and frozen input/source hash checks passed. The candidate remains experimental and no global default changed.
