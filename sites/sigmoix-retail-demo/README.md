# smart-retail-monitor — website demo

The Sigmoix AI website component of `smart-retail-monitor`.

For a GitHub source checkout, first follow [`../../docs/github-setup.md`](../../docs/github-setup.md). Credentials, dependencies, saved demo videos/posters and deployment-specific `.openai/hosting.json` are excluded. Copy `.openai/hosting.example.json` to `.openai/hosting.json` for local development and restore authorized demo media separately. The existing deployed website retains its assets and configuration.

Owner-private website with a saved supermarket demonstration, browser camera preview and real analysis of uploaded recordings. The existing Site identity and audience are preserved.

Pre-recorded Video also includes a saved personal-bag development demo at `#bag-placement-demo`. Its annotated MP4 has an inferred visual/audio review cue at 8.875 seconds, a jump-to-alarm button and download link. The clip contributed correction-training crops; this is not independent event accuracy. It uses a separate local experimental candidate and does not change the upload-analysis model. The saved player pauses when the other recorded player starts, the source changes, the Live tab opens or the page is hidden. Its source/output fingerprints and scope are in `public/assets/bag-placement-demo.json`.

In Pre-recorded Video, choose Upload Video or drop a recording, then Run Analysis. The recording is uploaded privately and queued for actual model inference. On completion, explore that recording's video/boxes and download its annotated MP4 or detection JSON. Recent analyses reopens persisted results. Sample boxes and provisional sample metrics are never applied to uploaded recordings. Confidence is a model score, not measured accuracy. Totals count boxes across frames, not unique objects.

Uploads support up to 1 GB and five minutes. Files over 100 MB use sequential 8 MiB multipart requests. Results expire seven days after job creation. A processor on the project computer polls outbound over HTTPS; the computer must be on and the user session active. Offline state disables new analysis while preserving preview and saved results. Camera input remains a local preview without live inference or recording.

New results include experimental bag/pocket interaction review. Bag candidates require a held-product/contact/disappearance/withdrawal sequence; pocket-region proposals remain uncertain. Optional bag review sounds fire once during playback. Evidence clips and named review notes are private, persist separately from predictions, and expire with the job. COCO bag/basket overlaps are suppressed; actual pocket openings and insertion are not automatically established. No independent event accuracy is claimed. See `../../docs/placement-review-v1.md` for behavior, limitations and data collection.

## Runtime

The supported Vinext starter produces a Cloudflare Worker plus static assets. Authored browser files and saved sample assets are under `public/`; `dist/` is generated. `worker/analysis-api.js` implements identity/ownership checks, bounded uploads, multipart completion, queue leases, cancellation, authenticated processing and ranged downloads. D1 stores jobs, multipart metadata and worker heartbeats. R2 stores private inputs and outputs. Native Sites publication provisions the declared `DB`/`BUCKET` bindings and applies immutable Drizzle migrations.

Production secrets are `INFERENCE_WORKER_KEY` and `SITE_PUBLIC_ORIGIN`. Never put these values or the private Site service bearer in browser code, source or deployment assets. `LOCAL_ANALYSIS_PREVIEW=1` exists only in ignored local `.dev.vars` for loopback testing and must never be configured in production. Sites supplies the trusted authenticated visitor identity.

The local processor is `../../scripts/run_upload_inference_worker.py`, using `../../configs/upload_inference_v2.json` and a mode-0600 private configuration. Frozen models: YOLO11n people with ByteTrack, corrected experimental held-product YOLO with the existing nested-fragment policy, experimental basket YOLO, YOLO11n COCO bag candidates and YOLO11n-pose. The processor verifies weight hashes and records source, result, runner and model fingerprints. Video is normalized to H.264 at 24 FPS, at most 1920 pixels per side, and exports are fully decoded before completion. Uploads are not added to training data.

## Development and validation

Use the Sites dependency, build, source synchronization and publication helpers documented by the Sites skill. Generate schema migrations with `npm run db:generate` and apply pending SQL to the local preview before testing. Run API tests with `node tests/analysis-api.test.mjs`. After a successful build, `node scripts/start-analysis-preview.mjs 8790` serves the built local Worker with private loopback configuration, polling file watching and persisted local D1/R2 state. Never copy local secrets into `dist/`.

Project documentation: `../../docs/recorded-video-upload.md`. Functional evidence: `../../outputs/upload_backend_v1/`. Real inference tests do not establish independent detection accuracy. Ownership, completed placement, concealment and theft recognition are not implemented. Existing provisional sample evaluation remains scoped to Test.mp4 and its related development references.
