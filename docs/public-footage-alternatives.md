# Continuing without user-made recordings — 2026-11-06

The user cannot record new videos. Continue development through public-source footage intake, while preserving the distinction between controlled laboratory development and grocery-store validation. Do not repeat requests for the user to make videos as a prerequisite.

## Verified downloadable source

[MNNIT Shoplifting Dataset, version 1](https://data.mendeley.com/datasets/r3yjf35hzr/1), by Mohd. Aquib Ansari and Dushyant Kumar Singh, lists CC BY 4.0 and provides `Dataset.zip`. Version 2 is metadata-only. Two small original members were downloaded for inspection, with member CRC checks, local SHA-256 hashes and complete video decoding. They are stored under `data/external/mnnit_shoplifting_v1`, with attribution and limitations in its README.

The samples are staged laboratory recordings. One source-labelled normal clip has empty-room sampled views; the source-labelled action clip shows hand-to-waist movement and shirt lifting. Exact insertion outcomes and bag geometry remain unverified. These are intake candidates, not accepted training labels or an independent grocery-store benchmark. No training or production change was made.

## Actual grocery CCTV intake completed

Seven original UCF-Crime video members have now been acquired through a pinned [public mirror](https://huggingface.co/datasets/jinmang2/ucf_crime): six indoor grocery/convenience-store scenes and one exterior auxiliary scene. Their 12,628 frames decode successfully (420.93 seconds). Local review includes eight exact-time excerpts, 28 selected native-resolution frames and five provisional bag-body suggestions. Open [the review page](../outputs/public_cctv_intake_v1/index.html).

The original [UCF-Crime project](https://www.crcv.ucf.edu/projects/real-world/) download endpoints were unavailable during intake. Original-media reuse permission remains unresolved; the mirror's CC0 label is not sufficient evidence of underlying rights. The [UCA author page](https://xuange923.github.io/Surveillance-Video-Understanding) specifies academic/research use, while its [repository](https://github.com/Xuange923/Surveillance-Video-Understanding) also lists Apache-2.0. Caption JSON was recorded with provenance and used only as interval-selection hints. All imported footage stays local-inspection-only, excluded from training and publication.

These 320×240 videos often hide small products and hands. No insertion event, exhaustive negative frame or independent accuracy has been verified. Two selected title-card frames are excluded; the exterior source is auxiliary. Store/session groups remain provisional, with two possible related grocery sources kept together. There is no train/test assignment. Human review fields remain blank, and source folder categories are not behavioral verdicts. Source records are in `data/external/ucf_crime_intake_v1`; selected-frame records are in `data/retail/public_cctv_review_v1`. Production models and alert rules remain unchanged.

## Sources that do not fill the current gap

[RetailS](https://github.com/TeCSAR-UNCC/RetailS) publicly releases anonymized pose sequences rather than raw RGB video, so it does not directly validate the current product/bag detector. [Shoplifting-Detection](https://github.com/1amitos1/Shoplifting-Detection) provides small public GIF samples, while the full recordings require contacting its authors. Their reuse rights and original timing remain unestablished in this project. No email requests have been sent.

Public footage can replace new user recordings for development. Accurate claims about the intended store environment still require relevant, independently reviewed evidence. Keep AI observations marked as such, group related recordings together, retain source provenance and distinguish object confidence from event accuracy.
