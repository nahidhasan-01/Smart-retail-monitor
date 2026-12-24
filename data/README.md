# Local data

Raw videos, third-party datasets, training crops and generated labels under `data/` are not included in the GitHub source repository.

- `raw/`: original recordings used for development; place your own permitted input footage here if desired.
- `test/`: supplied recordings and their provenance sidecars. A recording used for training becomes development data and must not later be reported as an independent test.
- `retail/`: prepared YOLO datasets, registries and evaluation material.
- `MERL_Shopping_Dataset/`: separately obtained MERL videos and MATLAB action annotations. Action intervals are not product bounding-box labels.
- `external/`: separately sourced datasets and footage, each subject to its own access and reuse terms.

The generic baseline accepts any readable local video path and does not require these datasets. Dataset-specific training/evaluation scripts require the registries and files described in their corresponding documentation. Source-side development annotation references remain under `scripts/annotations/`; they do not contain the associated images or establish independent human review.

Do not commit private customer recordings or assume that a source-code license grants rights to redistribute third-party footage. Independently permitted footage is needed for a new evaluation.
