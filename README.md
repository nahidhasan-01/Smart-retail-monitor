# smart-retail-monitor

A Sigmoix AI prototype for retail video analytics: person, product and basket detection, object tracking, and review alerts for possible product placement in personal bags.

## What the project does

- Processes recorded videos and exports annotated video, per-frame detections and run summaries.
- Detects people with YOLO11n and tracks them with ByteTrack or BoT-SORT.
- Provides custom training and evaluation workflows for held products and shopping baskets.
- Includes a website with pre-recorded video upload, analysis progress, confidence filters and downloadable results.
- Generates experimental review proposals from product, bag and wrist observations over time.
- Includes a separate local bag-placement candidate with image-supported product tracking and visual/audible review cues.

Live camera input currently provides a browser preview. Live inference and operational security alerts remain future work. A review cue is a request for a person to inspect the footage; it does not establish concealment or theft. Confidence scores are model scores, not measured accuracy.

## Models and architecture

| Component | Implementation |
| --- | --- |
| Person detection | Pretrained YOLO11n |
| Person tracking | ByteTrack; optional BoT-SORT in the baseline CLI |
| Held-product detection | Custom YOLO checkpoints and duplicate-box filtering |
| Shopping-basket detection | Separate experimental YOLO checkpoint |
| Personal-bag candidates | YOLO11n COCO bag classes; person crops in the local candidate |
| Wrist/body observations | YOLO11n-pose |
| Interaction review | Temporal evidence rules; image-supported optical flow in the local candidate |
| Website | JavaScript interface, React/Vinext and a Cloudflare Worker |
| Upload storage and processing | D1 job records, R2 media storage and an outbound Python inference worker |

The website upload processor uses the frozen settings in [`configs/upload_inference_v2.json`](configs/upload_inference_v2.json). The newer local bag-placement candidate is separate; adding its saved demonstration to the website did not replace the upload model.

## Run the general detection baseline

Use Python 3.11 or 3.12 and a virtual environment. From the repository root on Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_video.py /path/to/your/video.mp4 --max-frames 100
```

Omit `--max-frames 100` to process the complete recording. On Windows, use `.venv/Scripts/python.exe` in place of `.venv/bin/python`.

The first run downloads `yolo11n.pt` if it is missing. The default pretrained model detects general object classes; custom held-product and basket detection requires the corresponding trained checkpoints. CPU is the default. Each run creates an `outputs/run_.../` folder containing `annotated.mp4`, `detections.csv`, `summary.json` and coverage information.

## Website and recorded-video analysis

The website source is in [`sites/sigmoix-retail-demo`](sites/sigmoix-retail-demo). It separates browser preview from actual queued inference and keeps results specific to each uploaded recording. The configured processor must be running for new analyses to complete.

This repository contains the source. Private credentials, custom checkpoints, original recordings, saved demo media and generated results are kept outside Git. Follow [`docs/github-setup.md`](docs/github-setup.md) to prepare those local dependencies. Deployment also requires an authenticated website environment, D1/R2 bindings and separately configured processor credentials; cloning the repository does not provision that infrastructure.

## Validation

Install the worker dependencies to run the Python suite:

```bash
.venv/bin/python -m pip install -r requirements-worker.txt
.venv/bin/python -m unittest discover -s tests
```

The website API tests use Node.js 22.13 or later:

```bash
cd sites/sigmoix-retail-demo
node tests/analysis-api.test.mjs
```

Tests cover tracking policies, review-sequence guards, upload ownership, job leases, cancellation, retention and export behavior. Passing functional tests does not establish detection or event accuracy on unseen store footage.

## Repository layout

```text
configs/                    Frozen model paths, hashes and inference settings
docs/                      Workflows, experiments, limitations and project status
ops/                        Example inference-worker service unit
scripts/                    Annotation, training, inference and evaluation tools
scripts/annotations/        Development annotation references
sites/sigmoix-retail-demo/   Website, upload API and database migrations
tests/                      Python regression and functional tests
dataset.py                  YOLO dataset preparation/training helper
run_video.py                General video detection/tracking CLI
```

## Data and development status

Development used MERL shopping footage, supplied store recordings, AI-reviewed product labels and separately imported basket annotations. MERL action intervals are not product bounding boxes. Raw datasets and footage are not redistributed in this repository; see [`data/README.md`](data/README.md).

The ten-second bag-placement demonstration contributed correction-training crops. It is development evidence, not an independent test. Independent event precision/recall, false alerts per hour and delay on unseen store sessions remain unmeasured. Small or overlapping products, hands mistaken for products and missed bag detections remain important limitations.

Useful documentation:

- [Current project status](docs/project-status.md)
- [Recorded-video upload and processing](docs/recorded-video-upload.md)
- [Bag/pocket review policy](docs/placement-review-v1.md)
- [Local bag-placement candidate](docs/bag-placement-review-v3.md)
- [Product annotation workflow](docs/product-annotation.md)
- [Staged evaluation plan](docs/staged-evaluation-plan.md)

Historical documents refer to local `data/` and `outputs/` artifacts that are intentionally excluded from Git. Numerical development results in those documents retain their original scope and do not establish independent operational accuracy.
