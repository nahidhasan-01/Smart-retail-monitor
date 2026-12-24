# Using the GitHub source checkout

The source repository is [nahidhasan-01/Smart-retail-monitor](https://github.com/nahidhasan-01/Smart-retail-monitor). Its name is `smart-retail-monitor`; Sigmoix AI remains the project branding.

## Included source

The repository includes the video CLI, annotation/training/evaluation scripts, development annotation references, frozen inference configurations, Python tests, website source, API tests, database migrations and documentation. The repository's existing MIT license is preserved. Third-party notices, including the vendored stylesheet notice, retain their own terms.

Raw datasets, model binaries, generated experiment outputs, saved demo recordings, virtual environments, JavaScript dependencies, local tool state and credentials are excluded. Existing local recordings, checkpoints, results and the deployed website are preserved. Historical documents still refer to those local artifacts.

## General video baseline

Follow the root README to create a Python environment and run `run_video.py` on your own input. This path can obtain the default general-purpose YOLO model automatically. It does not reproduce the custom product/basket models.

The website processor and pinned experiment scripts verify exact checkpoint hashes. Restore your authorized checkpoints at the paths named by the relevant configuration, retaining the recorded hashes, before using those workflows. The frozen `configs/upload_inference_v2.json` profile is separate from the newer local bag-placement candidate. A fresh checkout cannot reproduce historical training or scores without the original local datasets and checkpoints.

## Website development

Use Node.js 22.13 or later. From the website directory:

```bash
cd sites/sigmoix-retail-demo
cp .openai/hosting.example.json .openai/hosting.json
npm run install:ci
node tests/analysis-api.test.mjs
npm run dev
```

The example declares only the `DB` and `BUCKET` binding names. Provision an authenticated deployment, its D1/R2 resources and private server configuration separately; local development does not grant access to the existing private Site. Apply the included database migrations to your local database before exercising job endpoints. The existing Sites workflow is documented in the component README.

Saved demonstration videos and posters are omitted. Restore the files listed in `sites/sigmoix-retail-demo/public/assets/README.md` from your own authorized local copy to use sample playback. Upload preview accepts a selected recording; actual analysis additionally needs a configured backend and processor. Live input remains preview only.

## Private processor configuration

Install `requirements-worker.txt` and restore the frozen model files. The worker reads `.secrets/analysis-worker.json`, with the following structure; the shown values are placeholders:

```json
{
  "site_url": "https://your-authenticated-site.example",
  "worker_id": "YOUR-WORKER-UUID",
  "worker_key": "YOUR-PRIVATE-WORKER-KEY",
  "site_token": "YOUR-PRIVATE-SERVICE-ACCESS-TOKEN"
}
```

Keep the directory private and the file mode `0600`. Configure the matching server-side `INFERENCE_WORKER_KEY` and `SITE_PUBLIC_ORIGIN` through your deployment's secret settings. Never place credentials in browser code or Git. The example service unit in `ops/` contains paths for the original development computer; customize those paths for your checkout before installing it.

The worker starts with:

```bash
.venv/bin/python scripts/run_upload_inference_worker.py --config .secrets/analysis-worker.json
```

No production credentials, custom model binaries, upload jobs or recorded customer media are supplied by cloning this repository.
