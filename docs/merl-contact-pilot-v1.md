# MERL hand/product contact annotation pilot

The pilot is complete: 28 full-frame MERL samples were visually reviewed and annotated. It supports further visible-hand and handled-product annotation, but **does not support training a reliable shelf-contact/release detector yet**.

Open `outputs/merl_contact_pilot_v1/index.html` to inspect all raw images, bounding boxes, visibility decisions, and exports. The overlays are annotations, not model predictions.

## Review scope and labels

Samples cover subjects 32, 33 and 34, first sessions, during the previously reviewed shelf interactions. Subject 32 stays in the training pilot and subjects 33/34 stay in the check pilot. These are previously seen development subjects, not independent evaluation. No reserved MERL subjects or five-video real-store test claim was introduced.

All 28 native 920×680 images were individually inspected. Raw frames use zero-based sequential decoding; no MATLAB action-slot mapping is required. This pilot does not resolve the earlier uncertainty about the original MERL label-index conventions.

The main annotation file is `scripts/annotations/merl_contact_pilot_v1.json`:

- 34 approximate visible-hand boxes. Box fingers/palm up to wrist when distinguishable; do not label forearms as hands or infer hidden hand extent.
- 12 handled-product boxes, including uncertain proposals explicitly excluded from product exports. This class covers visible manipulated items, not every stationary package on the shelf.
- 22 product–shelf contact states marked unknown; four clearly away-from-shelf observations; two frames without a separable visible handled product. Unknown/occluded contact is never a contact-negative label.
- Zero directly visible confirmed product–shelf contacts and zero directly observed release timestamps.

The companion `scripts/annotations/merl_hand_product_relations_pilot_v1.json` records eight visible hand–product handling pairs in five clear frames. Visible handling is distinct from contact of a product with a shelf. Unlisted pairs remain unknown, not negatives. All five handling examples are in the check partition, so there is no usable supervised relation-training partition in this pilot. Hand and product IDs are local to each image; no cross-frame identity, anatomical handedness, or ownership claim is made.

The shelf lip hides the distal hand or manipulated product in many sampled interaction moments. A visible forearm entering the shelf is useful reach evidence but does not reveal the contact interface. Nearness or projected box overlap does not establish physical contact. Earlier coarse event labels are not contact truth: notably, subject 33 frame 480 has unresolved red/orange product-instance count. Prior frozen event labels and results were preserved.

## Export safeguards

`data/retail/merl_contact_pilot_v1` contains separate hand and handled-product datasets. They are full-frame images and YOLO pixel-normalized labels, with separate train/check folders. An image is exported for a task only when the visible annotations for that task are sufficiently exhaustive. A partly labelled image is excluded, not written with an empty/background label. Hand and product completeness flags are independent.

Usable exports:

| Task | Training images / boxes | Check images / boxes |
|---|---:|---:|
| Visible hand | 1 / 2 | 13 / 24 |
| Handled product | 0 / 0 | 7 / 5 |

Two product-check images contain no visible handled product and are explicit visible-target negatives; hidden contact frames are excluded. Contact training eligibility additionally requires complete product labels. Sample files retain uncertain proposals for review without using them as training targets or backgrounds.

The YAML files are dataset descriptors, not a training recommendation. No training was started: the exhaustive training partitions are insufficient and direct shelf-contact positives are absent. No checkpoint or default inference pipeline changed. No contact accuracy is reported.

## Validation

97 repository tests passed, including 12 new data-boundary checks: split leakage across sessions, duplicate raw frames/images, uncertain-label exclusion, separate task completeness, direct-evidence requirements, box bounds/nonfinite values, provenance, and preventing absence from establishing release.

All 28 raw JPGs were verified byte-for-byte against sequential decoding and re-encoding of the source videos. Exported YOLO labels were round-tripped to the original boxes; image hashes and source-video hashes were checked. Dataset and annotation hashes are saved. This verifies reproducibility, not annotation correctness. Labels are AI reviewed and require human verification before accuracy claims.

## Next development decision

Proceed with **visible hand localization and temporal reach/retract evidence**, while leaving contact and release uncertain when hidden. Expand exhaustive hand/product training examples on existing development subjects before fitting a detector. For direct shelf contact or release timing, additional examples must actually expose the interface; a model cannot recover reliable supervision from hidden hands. This pilot does not require the user to gather footage before other MERL development continues.

The next experiment should reserve complete sequences for checks, include empty reaches and shelf touches while another item remains held, and separate visible handling from item transfer. It should not tune on the five relation-check frames or relabel unknown frames as negative to make training run.

## Scripts

```bash
.venv/bin/python scripts/prepare_merl_contact_pilot.py
.venv/bin/python scripts/build_merl_contact_pilot.py
.venv/bin/python scripts/finalize_merl_contact_pilot.py
.venv/bin/python -m unittest discover -s tests
```

These scripts preserve the completed pilot and refuse to overwrite its extraction/export/relation files. Future experiments need new versioned paths. `merl_contact_data.py` supplies the training-boundary validation logic.
