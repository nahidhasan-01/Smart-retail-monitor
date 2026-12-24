# Main MERL dataset: inventory, transfer check and association

This work restores the main MERL dataset to the current development workflow. The five user-recorded clips remain a separate domain. No dataset, historical training split, model or prior result is replaced. Independent testing remains skipped at the user's request.

## Full inventory

`scripts/run_merl_transfer_review.py` sequentially audits every local MERL video and its matching `.mat` file. The local inventory contains **106 videos, 41 subject prefixes, 440,490 decoded frames and 5,377 action intervals**. All 106 label files have matching videos, every video decodes to its container frame count, and no orphan label files were found. Raw interval endpoints, video/label hashes and metadata are preserved in `outputs/merl_transfer_review_v1/inventory.json`.

The label reader accepts five MATLAB `tlabs` cells and checks finite integer K×2 intervals, bounds, empty cells and inclusive endpoint behavior. It preserves simultaneous labels. A one-based inclusive convention is explicitly assumed for frame projection; local source documentation did not establish it independently. The original raw endpoints remain available. The official [MERL dataset description](https://www.merl.com/research/downloads/MERL_Shopping_Dataset) lists five action categories, but its page alone does not confirm the cell-to-name mapping or indexing. Accordingly the outputs display numeric label slots rather than attaching unverified names. Boundary alignment needs source confirmation before temporal evaluation.

These intervals are source annotations. They are not object boxes, person/product identities, association truth or predicted actions. No action recognition is implemented or scored.

## Two complementary runs

1. **MERL-specific reference plus association:** `outputs/merl_association_v1/index.html` uses preserved selected MERL V5 full-video detections for first takes of subjects 32–34. A derivative schema aliases their `product` class to `held_product` solely for the association reader. V5's original class and target remain carried visible products in the lower aisle ROI. Its model, original CSVs and source videos are unchanged. The annotation input video is linked read-only to its historical output.
2. **Real-video V4 transfer diagnosis:** `outputs/merl_transfer_review_v1/index.html` uses fixed V4 weights on the same three full MERL videos, using person input 640 and 480-pixel search windows, product input 480, confidence 0.25, global NMS IoU 0.5 and no window memory. It exports detections, experimental association and a source-label timeline. The video overlay explicitly says SOURCE GT slots; it is not predicted action output.

Subjects 32–34 were already reviewed during the earlier MERL model evaluation. This run consumes no newly reserved subjects and is a development comparison. It is not independent evaluation for either pipeline.

Every rendered frame is re-decoded and checked against source dimensions/count. Every product detection receives an association status. Links require repeated unambiguous geometric support from a current person track, but overhead views, occlusion, ID switches and false products can still produce missed or incorrect links. No ownership accuracy is claimed. Counts describe observations rather than unique people/items or correctness.

## Labeled comparison and annotation needs

`scripts/compare_merl_transfer_review.py` evaluates V4 on the existing 38 usable AI-reviewed MERL lower-aisle crops (28 targets) and reports the existing fixed MERL V5 crop result alongside it. It also scores V4's actual full-video detections restricted to the same reviewed ROI. Ten historically excluded frames remain excluded and are not silently treated as negatives.

The crop and person-window pipelines see different context. V5 uses its selected 960 input and NMS 0.25; V4 uses its fixed 480 input and NMS 0.5. These are descriptive fixed-system comparisons, not an isolated equal-preprocessing model ablation or new hyperparameter selection. Full-frame product accuracy is not measurable from lower-ROI labels alone.

`comparison.json` retains per-frame counts, hashes and settings; `annotation_priority_queue.json` identifies existing frames with V4 misses/false boxes. Review raw full frames and neighboring frames before assigning new labels. Future annotation needs are complete visible held-product boxes across the frame, visible person boxes, person/product instance identities, ambiguous overlap adjudication, negatives near stocked shelves, and temporal identities through pickup/carry/return. Do not infer ownership from this association output or create product boxes from action intervals. Do not merge generic full-frame products, lower-aisle carried products and manual hand crops without reconciling their annotation scope.

## Commands

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_merl_transfer_review.py
.venv/bin/python scripts/associate_existing_merl.py
.venv/bin/python scripts/compare_merl_transfer_review.py
```

Run scripts refuse to overwrite existing results. Existing output directories must be preserved; use a new versioned run for future experiments. The test suite includes label boundaries, overlapping intervals, invalid labels and association ambiguity/track changes.

## Completed result

Both three-video workflows verified all 12,050 frames. On the existing 38 usable crops, MERL V5 matched 19/28 targets with two false boxes. Real-video V4 matched 0/28 both on the same reviewed crop and in its actual person-window pipeline. Keep the two domain references separate. The priority queue contains 22 existing frames with V4 errors. All 46 tests passed; all 106 video/label hashes remained unchanged. See the versioned output report and comparison galleries for limitations and per-frame results.
