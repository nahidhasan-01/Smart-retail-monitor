# Shopping-basket dataset import

Requested source: [People and Shopping Carts, version1](https://universe.roboflow.com/test-g55c2/people-and-shopping-carts/dataset/1), by Test. The publisher overview lists basket/person/cart classes and CC BY4.0. Actual archive contents and attribution must be checked on import.

The initial anonymous download returned HTTP403 from the web page and HTTP401 from the dataset API. The user subsequently supplied `People and Shopping Carts.v1i.yolov8.zip`. It has now been imported as `data/retail/people_and_shopping_carts_v1`, with the source ZIP preserved under `data/external/shopping_baskets_v1/source.zip`. SOURCE.json now records the actual import, replacing the earlier pending record.

The exported version differs from the overview: it has only cart/person classes, no basket class. All223 image/label pairs passed decoding, box bounds, hash and exact duplicate checks. Source splits are train163, validation40, test20; annotations contain68cart boxes and349person boxes. Three duplicate data.yaml entries were byte-identical; one original copy is retained and the repetition is recorded. Original class IDs, labels, archive readmes, and source splits are preserved. `local.yaml` provides corrected local paths. Nothing is merged into MERL/phone datasets and no training is started.

The new importer `scripts/import_people_carts_v1.py` handles this supplied export without relabeling carts as baskets. Its output is not basket training data. Verification is saved under `outputs/shopping_basket_import_v1/verification.json`.

For actual basket detection, a dataset with explicit basket labels or a separate reviewed basket-annotation batch is still needed. The generic basket-only importer below remains available for a suitable authorized YOLO object-detection ZIP export. Use the dataset page's Download/Export flow while signed in and select YOLO bounding-box format. An archive path is sufficient; do not send an account password or private API key.

```bash
.venv/bin/python scripts/import_shopping_baskets_v1.py /path/to/downloaded-dataset.zip
```

The importer creates a separate `data/retail/shopping_baskets_v1` dataset only after validation succeeds. It preserves the original ZIP, publisher class map and readmes; keeps source train/validation/test assignments; maps only the basket class to `shopping_basket`; and validates image decoding, bounding boxes and exact duplicate leakage across splits. Missing label files and segmentation exports are rejected. Unannotated baskets and near-duplicates still require visual review. The output is product-independent basket supervision and must not be treated as exhaustively labeled person/product data. No existing dataset, model, or evaluation split is overwritten and no training starts automatically.

## Replacement candidate: visually checked public samples

`outputs/basket_candidate_review_v1/index.html` contains four downloaded previews from https://universe.roboflow.com/shopping-cartbusket/shopping-cart-busket. All four were visually inspected and show handheld-style baskets, including carried baskets and a basket at checkout. The overview lists shopping basket among its classes and CC BY4.0. The specific version export still needs verification; its anonymous API returned401. No full annotation archive or actual exported class map has been obtained, and previews are not training data. An authenticated YOLO ZIP export is still necessary. The basket importer now permits byte-identical repeated YAML metadata (conflicting duplicates remain rejected), and reads provenance from the actual archive instead of attributing another project. All8 importer tests pass.

## Basket ZIP received and imported

The user downloaded shopping cart-busket.v1i.yolov8.zip. Its actual class map is shopping basket/shopping cart. Imported83 images as a separate basket-only dataset under data/retail/shopping_baskets_v1: train55images52basket boxes, validation18images16boxes, test10images7boxes. Original archive, license readmes, original class map and source splits are preserved. Exact duplicate checks found no cross-split matches.

Thirteen source boxes had tiny rounding overshoots at image edges (five were basket boxes). Corrections were limited to at most0.005pixel in this archive, logged in the manifest, and originals remain in source.zip. Importer rejects corrections larger than0.05native pixel. All10 importer tests pass.

Twelve sample overlays were reviewed by AI. At least one basket label appears to enclose a wheeled-cart compartment; another sample has ambiguous bag-like containers. Source labels are not automatically trustworthy. Findings are preserved in outputs/shopping_basket_import_v1/basket_visual_review.json; training has not started. Review gallery: outputs/shopping_basket_import_v1/basket_index.html.
