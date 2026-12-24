# MERL person–product relationship review

This stage adds provisional relationship labels and evaluates association separately from product localization. Detector models, source detections, product/person track IDs and model defaults remain unchanged. The hybrid is a separate experimental candidate.

## Raw relationship annotations

39 raw frames from 13 short windows across MERL subjects32–34 were reviewed before new association predictions. Each window has three selected frames, ten frames apart. Existing product-review timestamps were sampling hints, not accepted ownership truth. Two additional subject32 windows were selected after the first raw review exposed ambiguity; this happened before association evaluation.

29 frames were labeled clear and ten uncertain. There are 26 held-product appearances and nine sequence-local item identities. Two empty-hand windows provide six reviewed negative frames. Person ID `actor1` and item IDs are local to each window, independent of tracker IDs; they do not stitch identities across windows/videos. A single physical product might recur under different sequence-local IDs.

Raw inspection found an unclear overlapping product count, hands/products moving out of frame, and a tiny item at a previously negative-labeled timestamp. These frames are uncertain, not negatives. Earlier frozen box labels are preserved, not rewritten. All 39 frames, uncertainties and adjacent-window comparison clips are available for audit. This is AI review by Codex, not independent human ground truth. The ten exclusions limit hard-case coverage. All usable frames contain one shopper, so the sample cannot measure multi-shopper ownership discrimination.

Development labels use subject32 (eight clear frames, five item appearances); checks use subjects33/34 (21 clear frames, 21 appearances). All subjects were already seen during earlier development, and independent testing remains skipped at the user's request. The 13 comparison clips each contain 41 video frames, but only three sampled frames per window have reviewed labels; no continuous ground truth is implied.

## First candidate and preserved failed gate

The upright body-side/hand-height proxy ignores many products near the front/top of an overhead person box. The first candidate replaced it with support near any person-box boundary, excluded the central torso region and retained the same temporal confirmation/ambiguity safeguards.

The original comparison froze labels, code and detector-input checksums before replay. Products and people were spatially matched at IoU0.5; linked person IDs had to map to the annotated actor. It reproduced all baseline statuses/IDs exactly. The first candidate improved strict check links0→11 but lost development links2→0 and added three spatially unmatched product links across both partitions. It **failed** its gate. `evaluation.json`, `plan.json` and the original candidate are preserved.

## Post-diagnosis follow-up

The hybrid preserves the original upright support and adds the overhead boundary support. It keeps three-observation confirmation, a maximum two-frame observation gap, candidate margin0.15 and uncertain/unassigned states. Unconfirmed product tracks stay uncertain; no identity is fabricated to bridge them. Missing current people, competing candidates and track changes can still break links.

Raw-frame diagnosis also showed that some so-called unmatched links were correctly assigned partial product boxes: the MERL product detector crops at y330, while the full visible held item can extend above that crop. Therefore the follow-up reports **two distinct matching policies**, without altering the labels or hiding the strict results:

- **Strict localization diagnostic:** original one-to-one IoU0.5 product matching. All first-run results remain available.
- **Relationship diagnostic:** strict IoU matches first; then a partial prediction may identify exactly one unmatched labeled item when its center is inside that item's box and at least60% of its own predicted area lies inside it. Matching remains one-to-one. An ambiguous partial box is not matched. Person-to-actor matching still requires IoU0.5.

The partial matcher and hybrid were introduced after inspecting failed cases. These are exploratory development results, not a pre-registered confirmatory benchmark. They do not convert the original failed gate into a pass or establish deployment readiness. Full-frame localization misses remain visible separately.

| Relationship diagnostic | Baseline | Hybrid |
|---|---:|---:|
| Development correct links / five item appearances | 2 | 3 |
| Check correct links / 21 item appearances | 0 | 13 |
| Check product appearances spatially matched by partial policy | 17 | 17 |
| Check detected items without a confirmed link | 17 | 4 |
| Check product misses under partial policy | 4 | 4 |
| Wrong/unresolved actor links on reviewed frames | 0 | 0 |
| Unmatched-product links under partial policy | 0 | 0 |

The follow-up relationship gate passed. On strict IoU matching the hybrid still has one unmatched product link in development and two in checks, and matches only11 check relationships. These differences must remain attached to the reported figures. Zero wrong-actor links in single-shopper scenes does not establish ownership precision in crowded scenes.

## Rendered outputs and remaining work

`outputs/merl_association_v3_candidate/index.html` links three full candidate videos, all13 short side-by-side clips (baseline left, hybrid right), complete association CSVs, labels and both evaluations. All12,050 full output frames and533 comparison-clip frames are decoded/checked. Every one of the6,738 source product observations has exactly one association row, with the original IDs and detector rows preserved.

No pickup, shelf return, concealment or placement event is recognized. Current links are geometric/temporal support, not verified physical contact or ownership. Remaining failures include upstream product misses, unconfirmed/fragmented product tracks, occlusion and uncertain instance counts. The sample does not justify global deployment or changes to the five real-video pipeline.

Before temporal action recognition, expand relationship review to longer complete interactions, difficult overlap and multiple shoppers. Review identity continuity separately; this sparse sample can describe interruptions at labeled moments but cannot certify all intervening frames.

## Reproduction and checks

The output manifests preserve raw image/video hashes, annotations, code and source detection hashes. The first candidate and hybrid are separate modules; historical association code was not edited.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/verify_merl_association_v3.py
```

Generation/evaluation scripts refuse to overwrite existing versioned results. The test suite covers ambiguity, temporal confirmation, missing people, track changes, duplicate tracks, partial-box matching, one-to-one matching and wrong-actor versus detector misses. All63 tests passed.
