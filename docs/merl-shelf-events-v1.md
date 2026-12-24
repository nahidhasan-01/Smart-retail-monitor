# MERL shelf-event prototype v1

The first shelf-motion prototype is implemented and evaluated, but it does **not** recognize the reviewed pickups and returns reliably. Keep the existing pipeline defaults unchanged.

Open `outputs/merl_events_v1/index.html` for the three interaction clips, provisional visual outcome intervals, proposals, frozen plan, and diagnostic report.

## Data and label conventions

Uses the main MERL dataset: subjects 32, 33, and 34, first sessions. Replays the existing person detections, V5 product detections, confirmed continuity IDs, and hybrid person associations across all 12,050 frames. No models were retrained and no detector boxes or source track IDs were changed. Subjects 35–41 remain reserved. The five real recordings are not substituted for MERL.

The [official MERL page](https://www.merl.com/research/downloads/MERL_Shopping_Dataset) lists Reach To Shelf, Retract From Shelf, Hand In Shelf, Inspect Product, and Inspect Shelf. The original README could not be retrieved. The cell-to-name order and frame-index convention therefore remain unverified. Clips display numbered MAT slots under an explicit one-based, inclusive assumption. Numeric raw endpoints are exported. These slots never enter the proposal engine or outcome evaluation.

All new visual annotation intervals use zero-based decoded raw frames with inclusive endpoints. The review covers three context windows totaling 1,093 frames. Review evidence comprises 75 full-frame samples at 15-frame spacing and 28 enlarged detail samples, not exhaustive motion review. Six coarse outcomes are provisional AI visual annotations; two ambiguous intervals remain excluded. No human or independent accuracy claim is supported. The multi-item interaction near subject 33 frame 690 is unresolved.

## Implementation

`scripts/merl_event_proposals.py` accepts only currently detected products with confirmed continuity IDs and current confirmed person links. It proposes outward/inward shelf motion after sustained observations in fixed near/far bands. Missing detections, changed actor links, expired observations, and changed continuity IDs cannot be joined into transfers. Disappearance never establishes a return. Proposals explicitly require visual confirmation; neither person association nor motion proves ownership or item transfer.

Initial settings: shelf edge y330, near product-center y≤370, far center y≥410, three observations at each endpoint, six observations total, maximum inter-observation gap three frames, maximum trajectory duration 90 frames, per-direction cooldown 60 frames. Settings and annotations were hashed before replay; they were not adjusted after evaluation. These are initial engineering choices, not calibrated action boundaries.

The existing product detector sees only the lower-aisle crop y330–680. It has no shelf-contact detector, hand pose model, or classifier for whether an item remains on a shelf. It cannot establish bag, basket, pocket, concealment, or theft outcomes.

## Results and practical limit

All 12,050 input frames were replayed. The algorithm emitted 14 full-video motion proposals: five in subject 32, three in subject 33, and six in subject 34. All 14 lie outside the selected review windows and remain unassessed. None of the six provisional outcomes had a proposal ending within its coarse interval. Outcome accuracy is deliberately null. A temporal match, had one occurred, would not establish correct item or actor identity.

Diagnostics show two problems. First, **no linked observation reached the fixed far band inside any of the six event intervals**. Legitimate inspections happen close to the shelf, so the initial geometry does not express those interactions. Second, 32–74 frames per interval had no product detection, leaving incomplete trajectories. These counts include all products in an interval and cannot be attributed to the designated item without further box labels. Continuity and link interruptions further restrict evidence. Do not interpret this failure as proof that the six observed interactions did not occur.

The next implementation should collect full-frame hand/product evidence at the shelf and distinguish contact, item leaving, and item release. It should use separately reviewed examples, including an already-held item during a shelf touch. Loosening these distance thresholds against the same six examples would not demonstrate recognition.

## Validation and reproduction

85 repository tests passed, including ten new guards for motion direction, reversal, disappearance, static held items, gap expiration, actor changes, fragmented IDs, endpoint jitter, old origins, and duplicate/frame-order rejection. All three exported clips were fully decoded: 271 + 431 + 391 = 1,093 frames. Frozen input, source-video, annotation, and review-image hashes were checked after processing.

Scripts refuse to overwrite the frozen experiment. A fresh version/output directory is necessary for a future run.

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/run_merl_events_v1.py
.venv/bin/python scripts/diagnose_merl_events_v1.py
```

The run command now intentionally refuses because `outputs/merl_events_v1` already contains the preserved result. No defaults were promoted.
