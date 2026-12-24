# Held-product overlap diagnosis v1

Basket development is deferred. This diagnostic uses the frozen phone V4 held-product detector and the exact person-search windows from the preserved full-video run. It performs no basket inference and changes no defaults, weights, thresholds or labels.

All 50 existing AI-reviewed development moments reproduced the historical exported CSV scores: 64 matches, one false box and five misses. In the 21 moments with two references, 37 of 42 product appearances matched, with one false box. These include training moments and are not independent accuracy measurements.

All reference boxes fit fully inside at least one search window. Comparing proposals before and after global NMS found zero lost true matches. All five misses were already present before global merging. Per-window model NMS is still active, so this does not isolate model-internal suppression from model detection failure. Increasing global NMS IoU is not supported by this evidence.

The five missed moments are saved in improvement_queue.json and the gallery. AI visual review shows difficult overlapping/partly occluded or shelf-adjacent packets. Moment 60 has substantial overlap and a broad prediction; its per-item label boundaries deserve review before training. A broad box must not be mechanically split into invented items. Adjacent views should resolve label uncertainty first.

All 151 existing tests passed. Every scored moment was independently replayed from the preserved runtime CSV, and model/window hashes were checked. Main MERL data and reserved subjects 35–41 were not read or modified. Existing models are preserved.

Next implementation task: review neighboring views for the five queued misses, prepare explicit per-instance development corrections where visually supported, and compare a separately versioned candidate against the frozen V4 baseline. The current findings do not establish a successful detector improvement.

Results: outputs/held_product_overlap_v1/index.html.
