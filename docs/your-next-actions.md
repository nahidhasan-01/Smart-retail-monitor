# What to provide next

The technical preparation is complete: the fixed V5 model, three full annotated MERL videos, a 48-image human review page, separate review-file validation, and staged video intake checks are available. New recordings and independent human judgments are still missing. The current [intake report](../outputs/staged_intake/status.json) records those gaps. No new model has been trained in this preparation stage.

1. Open [the human review page](../outputs/aisle_multisession_review/human_review.html) in a browser. Inspect all 48 raw images before revealing boxes. Enter your name, correct visible product boxes, and mark uncertain views for a second reviewer. Save drafts and download the review JSON. Place the exported file at `data/raw/human_review_draft.json`. Do not mark uncertain labels accepted just to finish the sheet.
2. Record twelve original clips, about 2–3 minutes each, following [the session plan](staged-evaluation-plan.md). Use the intended camera, including hands, shelves and receiving containers. Include single products, two or three overlapping products, empty hands, and pickup/return/basket sequences. Save them as `data/raw/DEV01.mp4` through `DEV06.mp4`, and `data/raw/EVAL01.mp4` through `EVAL06.mp4`. Use separate actual recording sessions; keep takes from one session in the same split. Prefer different performers and product combinations for evaluation.
3. Fill performer and camera IDs in [staged_sessions.csv](../data/raw/staged_sessions.csv). Leave resolution/FPS blank if unknown; the checker reads them from video. Update recording status when recorded. Keep human label status pending until those new videos are actually annotated; the existing 48-image review does not annotate the new videos.
4. Tell me the files are ready. I can check them, configure the camera crop, assist with development annotations, train on development data, and evaluate the frozen model on reserved sessions. New staged labels still need human verification. Independent review of uncertain cases remains a human task.

You do not need to train a model or run terminal commands yourself. For reference, the intake check is:

```bash
.venv/bin/python scripts/check_staged_intake.py --review data/raw/human_review_draft.json
```

This fully decodes available recordings, reports missing metadata, detects byte-identical clips and invalid split/path assignments, and validates the exported review structure. File hashes cannot prove that two clips are independent takes or that they have no overlapping content. The checker does not overwrite source footage, frozen labels or model weights, and never automatically certifies training readiness.
