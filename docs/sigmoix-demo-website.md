# Sigmoix retail vision demonstration

Published owner-private website: https://sigmoix-retail-demo.nhjoy2001.chatgpt.site
Latest publication and verification details are retained in `outputs/site_recorded_upload_v1/publication.json`. The [video workspace](video-sections.md) separates Pre-recorded Video from Live Video camera preview. Pre-recorded Video now supports [selecting local recordings](recorded-video-upload.md) through Upload Video or drag-and-drop. These are local previews without connected AI inference or persistent server storage. Earlier section, correction and original publication records remain in their respective output folders.

The latest [hand/handle correction](hand-handle-correction.md) and assets are in `outputs/sigmoix_hand_handle_demo_v2`. The original run described below is preserved as historical evidence. The current website uses the corrected experimental model: product1 TP/0 FP/1 FN across10 accepted frames, with four uncertain frames excluded. Its first two seconds have no product boxes. The updated checks and169 passing tests do not establish independent accuracy.

The website in `sites/sigmoix-retail-demo` presents the supplied `data/raw/Test.mp4`. It contains the ten-second source, synchronized model overlays, class and confidence filters, playback controls, provisional precision/recall results, and a downloadable twenty-second branded presentation. It uses buildless HTML, CSS and JavaScript.

The source recording's origin has not been established. This demonstration does not establish authentic CCTV provenance, ownership, completed placement, concealment, theft or alert recognition. Scenario chapters are AI-reviewed descriptions, separate from detector output.

## Evidence

`outputs/sigmoix_test_demo_v1/plan.json` freezes the source, three model hashes, inference settings and runner hash. `detections.json` records all 240 frames. Existing model weights and the pinned V4 baseline were preserved; basket predictions are an experimental demonstration layer, without promoting the basket model.

Reference boxes were inspected from original frames before viewing the predictions. They remain provisional AI references, not human verified or independent accuracy. Matching uses one-to-one IoU of at least 0.5 and a fixed confidence cutoff of 0.25.

| Class | Reviewed frames | Matched | False detections | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Person | 10 | 10 | 0 | 0 | 100% | 100% |
| Held product | 7 | 0 | 1 | 2 | 0% | 0% |
| Basket | 10 | 9 | 0 | 1 | 100% | 90% |

Held-product frames 120, 168 and 192 are excluded because the visible item boundaries or holding state are uncertain. These small sample results are displayed with their denominators and limitations. No overall accuracy percentage is inferred. Confidence is an individual model score; moving the website slider filters the saved predictions and does not rerun evaluation.

Artifacts include `review/annotations.json`, `metrics.json`, `evaluation_rows.json`, `media_verification.json`, `browser-qa.json`, and desktop/mobile screenshots. All 155 existing tests passed. Independent checks reproduced the evaluation, verified hashes and fully decoded the source, annotated video and presentation.

## Local preview and outputs

Serve `sites/sigmoix-retail-demo/dist` with an HTTP static server supporting byte ranges for reliable video seeking. The deployed static host supports the intended video delivery. Open the served index; opening it as a local `file:` URL prevents JSON loading in many browsers.

- `dist/assets/test.mp4`: unchanged supplied source.
- `dist/assets/annotated.mp4`: ten seconds with actual detector boxes and scores.
- `dist/assets/sigmoix-demo.mp4`: twenty-second presentation with title cards, detector output, original/annotated comparison and limitations.
- `dist/data/`: frame predictions, provisional references and metrics.

The registered Site identity is preserved in `.openai/hosting.json`. Its audience is owner-private. Publish updates through the Sites source helper and native deployment tools; do not commit credentials.

## Reproduction

`scripts/build_sigmoix_test_demo_v1.py` performs fixed-model inference and refuses to overwrite an existing completed detection artifact. Preserve the current evidence before starting a distinct run. `scripts/evaluate_sigmoix_test_demo_v1.py` evaluates the recorded predictions. `scripts/render_sigmoix_presentation_v1.py` creates browser-compatible H.264 exports; its FFmpeg path currently points to the portable binary used for this run, `/tmp/sigmoix-media-tools/ffmpeg`.

Further model improvement needs new evidence and independent review. In this clip, held-product localization remains the clearest limitation; presentation work does not resolve it.
