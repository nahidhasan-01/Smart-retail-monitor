# Short-term product continuity experiment

This stage addresses product tracker ID changes and unconfirmed detections that interrupt person–product links. It does not retrain either detector, modify raw detections or replace any previous default. The original raw product IDs remain visible/exported separately from the new experimental continuity IDs.

## Dense target-item review

123 consecutive raw frames from three 41-frame MERL windows were prepared without prediction overlays: subject32 around frame2520 for development, subject33 around514 and subject34 around2391 for checks. These windows were deliberately selected from known failure cases. They are previously seen subjects from one camera, not an independent benchmark.

Codex manually placed boxes at27 keyframes, proposed intermediate boxes by linear interpolation every five frames, and visually reviewed all dense raw target crops. Small corrections were made before candidate inference. Eight subject32 frames with target extent obscured by the shopper's head are uncertain;115 target frames are reviewed. Labels are provisional AI review, not independently human-certified. Proposed geometry for uncertain frames is retained but excluded from scoring.

Each window labels **one designated visible target**, not every object in the scene. Small other held items may exist outside this target scope. Unmatched detections in these dense windows cannot automatically be called false products or false links. Person/item identity is local to the window and never inferred from the original tracker IDs. Crowded/crossing or multiple-lookalike-item behavior is not measured by this sample.

## Continuity algorithm

`scripts/product_continuity.py` adds a separate ID using short-term box geometry and bounded constant-velocity prediction. It uses a maximum three-frame gap, a three-observation confirmation minimum, area/center-distance/IoU gates, and mutual best matches with ambiguity margin0.15 in both directions. A matching raw ID gives only a small0.05 hint; it never overrides incompatible geometry or ambiguous alternatives.

The module emits no observations through missing-detection frames. Competing matches remain uncertain and reset affected association confirmation. Long gaps start new tentative tracks; there is no long-gap re-identification, appearance model or identity stitching across videos. Multiple detections never receive the same confirmed continuity ID in one frame. New continuity IDs are spatial hypotheses, not verified product identities.

Association uses the unchanged experimental hybrid geometry. It receives the new ID only after continuity confirmation and still needs its own three supported observations. Both confirmation layers and current-person requirements remain enforced. Raw IDs and all source box/score rows remain unchanged. The new ID can remain stable when raw IDs change or are blank, but does not create a missing product detection.

## Frozen comparison

`outputs/merl_product_continuity_v1/plan.json` freezes annotations, algorithm/settings, prior matching code and source detection checksums before the comparison. No threshold sweep or post-result matcher change was made. The baseline exactly reproduces the previous hybrid association statuses/IDs.

Matching uses the prior stage's already-documented relationship policy: strict IoU0.5 first, then a unique partial prediction whose center is inside the target box and at least60% of its predicted area is inside it. This evaluates continuity for the designated target and does not imply full-frame detection accuracy. Uncertain frames are excluded.

| Dense reviewed measure | Baseline raw IDs | Continuity candidate |
|---|---:|---:|
| Development target frames | 33 | 33 |
| Development confirmed-ID frames | 24 | 33 |
| Development correct person-link frames | 18 | 33 |
| Development fragments | 4 | 1 |
| Development observed ID changes | 2 | 0 |
| Check target frames | 82 | 82 |
| Check spatially matched detection frames | 67 | 67 |
| Check confirmed-ID frames | 51 | 66 |
| Check correct person-link frames | 47 | 64 |
| Check fragments | 5 | 5 |
| Check observed ID changes | 1 | 1 |

The frozen gate passed: coverage/links improved, aggregate fragmentation did not worsen, and earlier reviewed relationships did not regress. On the previous29-frame relationship sample, correct links improved from3→4 in development and13→17 in checks, with no additional wrong/unresolved/spatially-unmatched links under that fixed matching policy.

The subject34 window still has15 target frames without matching detections. Its fragment count increased3→4 even though identified matched frames improved11→25 and correct links7→23. Subject33 improved from two fragments to one, leaving combined check fragments unchanged. This per-window tradeoff must not be hidden by pooled results. The candidate cannot recover products the detector never returned.

A fragment is a contiguous run of the same confirmed ID on matched reviewed target frames; unconfirmed/missing observations break runs. An observed ID change compares successive confirmed IDs for the same continuously reviewed target, including interruptions. False-merge rate is unmeasured because the dense sample has one designated target per video window. Synthetic ambiguity/crossing-style tests are useful guards, not a substitute for real multi-item labels.

## Outputs and verification

Open `outputs/merl_product_continuity_v1/index.html`. Start with `clips/32_2520.mp4`: left is the raw-ID baseline; right is the continuity candidate. `R` labels retain original raw tracker IDs (`R?` means unconfirmed); `C` labels denote the separate confirmed continuity ID. Tentative/ambiguous continuity is explicitly labeled. All three full videos and complete `tracking.csv` files are linked.

All12,050 full-video frames and123 comparison-clip frames are re-decoded and checked. All6,738 product observations remain tied to the original detection row and raw ID. Detector input hashes, original annotations and frozen code checks are verified. No boxes are drawn for absent detections and no association points to an absent person. All75 tests passed, including competing matches, raw ID recycling, long gaps, missing observations and confirmation resets.

The candidate remains an explicit development output. No global model/tracking default is promoted, no production reliability is claimed and no action recognition is added. More reliable end-to-end events still require better small-product detection and reviewed longer sequences with overlapping items and multiple shoppers.

## Verification commands

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/verify_product_continuity.py
```

Versioned preparation/evaluation/render scripts refuse to overwrite existing outputs. Annotation provenance is in `scripts/annotations/merl_continuity_keyframes_v1.json` and `merl_product_continuity_v1.json`; intermediate proposal images and all raw frames remain available for audit.
