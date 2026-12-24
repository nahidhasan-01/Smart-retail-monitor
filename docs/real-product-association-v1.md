# Experimental person–product association

Independent evaluation was skipped at the user's request. This stage uses the five existing V4 development outputs. It does not train a model or modify the detector, its defaults, raw recordings or previous results.

`scripts/associate_real_products.py` reads every V4 person/product detection from `outputs/real_store_video_runs/run_10d0c16e`. It proposes links using a body-side/hand-height geometric region. This is a heuristic, not hand pose estimation. Candidates must have a geometric score of at least 0.35 and exceed the next person's score by 0.15. The geometric score is not a calibrated probability.

A confirmed product track needs three observations supporting the same current person track. Observations can be separated by at most two frames; a larger gap or changed candidate restarts confirmation. Ambiguous support or a missing current person when the product is observed clears its association. Unconfirmed product tracks stay uncertain. Multiple products may link to the same person. State resets between videos. IDs are local tracker IDs; no identities are stitched between fragmented tracks or videos.

Every original product detection receives exactly one exported row, including uncertain and unassigned cases. `candidate_person_id` is tentative geometric support; only `linked_person_id` denotes a temporally supported proximity link. Neither field proves the person holds or owns the item. False shelf detections can receive links, body geometry can miss raised or occluded hands, and track ID switches can create incorrect links. No purchase, concealment, pickup, return, placement or suspicious-action decision is made.

## Outputs

Open `outputs/real_product_association_v1/index.html` for five annotated videos and sampled frames. Yellow lines show supported proximity links; orange labels show other statuses. Each video folder contains `associations.csv`, `summary.json`, `associated.mp4` and screenshots. The original V4 detection boxes remain visible. Summary counts are detection-frame counts, not unique products, people, or accuracy.

The frozen run settings and source hashes are in `plan.json`; `report.json` gives processing/frame counts. `verification.json` checks association row coverage and that every linked person is detected in the same frame. All rendered frames are re-decoded and checked for expected dimensions/count. Videos preserve nominal FPS and are silent; timing remains approximate because of the previously documented source container/decoder discrepancies.

## Reproduction

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/associate_real_products.py --out outputs/real_product_association_new_run
.venv/bin/python scripts/verify_product_associations.py
```

The verifier targets the original V1 output folder. The associator refuses to overwrite existing results. No association accuracy is reported because person/product ownership truth has not been annotated. Structural tests cover ambiguity, person disappearance, ID changes, long gaps, temporal confirmation, multiple products and invalid frame order.

Before adding placement recognition, review links at representative pickup, carrying and return sequences and annotate person/product instance identities. Detector output alone cannot establish the ground truth for action recognition.
