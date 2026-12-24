# Analyze a recorded video on the website

Open [Sigmoix AI](https://sigmoix-retail-demo.nhjoy2001.chatgpt.site/#pre-recorded), choose **Upload Video**, then **Run Analysis**. The browser initially previews the file locally. Run Analysis uploads it privately and shows upload, preparation, detection and export progress. On completion, inspect that recording's actual detections and download its annotated MP4 or detection JSON. Recent analyses reopens results after a reload. Use sample demo restores Test.mp4 and its separate provisional evaluation.

Analysis supports recordings up to **1 GB and five minutes**. Files over 100 MB use 8 MiB upload parts. Supported files that the browser cannot preview can still be sent for validation/conversion. Corrupt or unsupported input produces an error without synthetic detections. Cancel stops an upload or asks the processor to stop. Selecting another video invalidates the previous workflow so stale results cannot replace it.

## Processing and storage

The private website uses D1 for job records and R2 for media. Every browser job/list/file operation checks the signed-in visitor's owner ID. Mutations also check the public website origin. The processor uses a separate server worker key and the Site service-access bearer, sent only to this Site without following redirects. Keys are never included in browser code or deployment output.

The project computer performs inference through an outbound polling worker. **Keep the computer on and the user logged in.** Its enabled user service starts automatically on login. Offline state is displayed on the website; new analyses are disabled until a heartbeat returns. Saved results and previews remain usable. The worker handles one recording at a time, refreshes its 90-second job lease, recovers interrupted jobs and releases work during shutdown.

```bash
systemctl --user status sigmoix-upload-worker.service
journalctl --user -u sigmoix-upload-worker.service -n 50
systemctl --user restart sigmoix-upload-worker.service
systemctl --user stop sigmoix-upload-worker.service
```

The authored unit is `ops/sigmoix-upload-worker.service`; it uses the project virtual environment and `.secrets/analysis-worker.json` (private directory, mode-0600 file). Install dependencies with `.venv/bin/python -m pip install -r requirements-worker.txt`. Site service credentials are separate from short-lived source Git credentials. If service access is denied, refresh supported service credentials privately; never paste them into a webpage, command argument or source file. An unauthenticated processor will appear offline.

Jobs become inaccessible seven days after creation. The running worker cleans expired hosted jobs hourly, five at a time, and purges generated local UUID job directories older than seven days. Original input and intermediate files are removed locally after each attempt. Power-off can delay physical deletion of expired hosted bytes until the processor next runs cleanup. Uploads are not registered as dataset sources or used for training. Original videos in `data/` are preserved.

## Models and outputs

`configs/upload_inference_v1.json` freezes exact model paths, SHA-256 hashes and settings. People use pretrained **YOLO11n with ByteTrack**. Products use the corrected experimental held-product YOLO checkpoint with the existing nested-fragment policy. Baskets use the experimental basket checkpoint. The separately pinned five-phone V4 baseline is unchanged. Video is normalized to H.264, 24 FPS, at most 1920 pixels per side, with padding for small inputs; timestamps and boxes refer to that normalized source. The annotated export is fully decoded before publication.

Each result includes `source.mp4`, `annotated.mp4`, `detections.json` and `summary.json`. JSON contains actual per-frame boxes, classes, confidences and person track IDs. Summaries record original-source hash, normalized/detection/export hashes, model signature, runner hash, thresholds and per-frame box totals. Product and basket boxes have no tracking/ownership identity. Track IDs can change after occlusion.

**Confidence is not accuracy.** Uploaded recordings have no independent ground truth, so the page shows scores/counts without accuracy claims. Product/basket detection remains experimental and can miss objects or produce false boxes, especially with hands, occlusion or overlapping products. Ownership, basket placement, concealment, theft recognition and alerts are not implemented. Live Video remains browser camera preview only.

## Verification

`outputs/upload_backend_v1/browser/verification.json` records 20 passing browser checks and zero runtime exceptions, including an actual 117 MB phone upload through multipart requests, 1,390 processed frames, source-hash matching, own-recording overlays/downloads, cancellation, corrupt-input failure, saved results, sample separation, synthetic-camera roundtrip and 320/390 pixel layouts. No physical camera was accessed. These functional checks on related development footage do not measure independent accuracy.

`outputs/upload_backend_v1/local_e2e/verification.json` verifies actual processing of all 240 Test.mp4 frames, fully decoded annotated video, replayed counts and source/result hashes. Nineteen API checks cover owner isolation, origin checks, limits, multipart metadata/cancellation, exclusive claims, stale leases, interruption recovery, retention and ranged downloads. All 173 Python tests pass, including worker transport, stale heartbeat protection and safe generated-file retention.

For a real deployed API check, with private credentials already configured, run the following on one line using a new output directory:

```bash
.venv/bin/python scripts/verify_uploaded_analysis.py --base-url https://sigmoix-retail-demo.nhjoy2001.chatgpt.site --config .secrets/analysis-worker.json --output outputs/upload_backend_v1/production_e2e
```

Service verification jobs use a separate owner, so they do not populate the visitor's Recent analyses list. Deployment verification is recorded separately after publication; local results alone do not prove hosted execution.

The additional progress-navigation browser check confirms that opening View progress for the active job does not cancel it; explicit cancellation still works. Final server cancellation safeguards were rechecked through actual uploads, inference and corrupt-file handling after their API race tests passed.

Hosted verification completed on 2026-10-30. `production_e2e/verification.json` verifies 240 Test.mp4 frames; `production_phone_e2e/verification.json` verifies all 1,390 IMG_1468.MOV frames after the actual browser multipart upload. Both downloaded annotated exports were fully decoded and their source/result hashes verified. `production_browser/saved-result-verification.json` records six passing deployed-browser checks, including explicit playback and protected ranged downloads. The first service-authenticated metadata preload timed out; reopening the saved result and explicitly playing it passed with no runtime exceptions. This diagnostic is retained rather than counted as a passing first attempt. Publication/source provenance is in `outputs/upload_backend_v1/publication.json`.

New analyses now use the v2 profile and include [experimental recorded bag/pocket review](placement-review-v1.md), optional bag review cues, private evidence clips and saved annotation notes. Pocket-region proposals stay uncertain and silent. Prior upload/backend verification above is historical; current interaction verification and remaining event-label requirements are documented separately.
