# Completed AI review of the real-store pilot

At the user's request, Codex completed a second visual review of all 40 prepared frames and checked neighboring sequentially decoded video frames for the 13 initially ambiguous cases, plus the pink-box frame. The records identify the reviewer as AI. No human identity or independent human verification is claimed.

The development dataset is `data/retail/real_held_products_development`: 27 retained 480x480 hand-area crops, 38 held-product boxes, and one empty-hand crop among the 27 images. Thirteen unresolved crops are excluded entirely from the label directory; an omitted ambiguous crop is not a negative training example. Source videos and the original draft are unchanged. The AI review export is `data/raw/real_product_ai_review.json`.

View [the complete gallery](../outputs/real_annotation_adjudication/index.html) and [machine-readable status](../data/retail/real_held_products_development/status.json). Every crop has a source video, zero-based sequential frame, approximate time, original crop bounds, source-image hash, crop hash and reviewer metadata. Source video SHA-256 hashes are also recorded.

Neighboring frames clarified that frame index 30 in the review has one held gold/red packet; nearby blue/white material is on the shelf. Index 6 was excluded because the pink box is at the shelf and then lifts, leaving held status at the sampled frame unclear. Remaining uncertain hands/overlapping instances stay excluded. Previously corrected coordinates, including the small red/silver packet in index 7 and green packet in index 18, are taken from the frozen draft rather than stale preliminary contact sheets.

## Target and split

Class 0 is `held_product`: an individually distinguishable visible product grasped or carried within the crop. Stocked shelf products are outside this target. These labels must not be merged unchanged with generic shelf-product labels or treated as complete full-frame labels. The crops isolate the inspected shopper and omit unresolved background shoppers. Manually chosen hand crops are development samples, not a deployment crop policy or an independent benchmark.

All five source videos remain one conservative development group because participant/session relationships are unconfirmed. No validation/test split has been fabricated, and no model has been trained from this batch. No data.yaml is emitted. Separate original recording sessions are needed to complete independent validation/testing. Crops from the same footage do not create new independent sessions.

## Verification

```bash
.venv/bin/python scripts/finalize_real_product_ai_review.py --validate
```

Checks cover all 40 review decisions, retained/excluded membership, class/box bounds, label agreement, image/video hashes, crop geometry, provenance and conservative grouping. The validation explicitly preserves `human_verified: false`.

The original human review page remains optional and separate. The AI export deliberately uses a different schema from human-review exports; do not rename it as a human review file. Frozen original drafts and older experiment datasets remain preserved.
