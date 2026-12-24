"""Fixed hand/handle correction experiment; all checks are consumed development.

Prepare first, then run baseline, train, candidate and report as separate phases.
``all`` runs those phases in order. Repeating a phase verifies and reuses its
completed artifacts; partial evaluation resumes without discarding trained weights.
An incomplete training directory is preserved and requires explicit investigation.
The script never changes a baseline pointer, presentation site or source labels.
"""

import argparse
from collections import defaultdict
import csv
import html
import json
import math
import os
from pathlib import Path

# Set thread limits before importing numerical libraries in a fresh process.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "4"

import cv2
import torch
import yaml
from ultralytics import YOLO

from report_real_store_video_run import score, total_scores
from run_real_product_runtime_v4 import evaluate, runtime_original
from run_real_store_videos import merge, sha

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/retail/hand_handle_correction_v1"
OUT = ROOT / "outputs/experiments/hand_handle_correction_v1"
BASE_DATA = ROOT / "data/retail/held_product_overlap_v3"
WEIGHT = ROOT / "outputs/experiments/real_product_runtime_v4/training/weights/last.pt"
TEST_SOURCE = ROOT / "data/raw/Test.mp4"
TEST_RUN = ROOT / "outputs/sigmoix_test_demo_v1"
PHONE_RUN = ROOT / "outputs/real_store_video_runs/run_10d0c16e"
REVISED = ROOT / "outputs/experiments/held_product_overlap_v3/revised_development_references.json"
RUNTIME = ROOT / "data/retail/real_held_products_development_v4/runtime_review.json"
REGRESSION_DATA = ROOT / "data/retail/real_held_products_development_v3"
REGRESSION = REGRESSION_DATA / "regression/frames.json"
TRAIN_KWARGS = dict(
    epochs=20, patience=0, device="cpu", imgsz=480, batch=4, workers=0,
    seed=42, deterministic=True, optimizer="AdamW", lr0=0.00015,
    mosaic=0.25, close_mosaic=5, degrees=5, translate=0.05, scale=0.15,
    fliplr=0.5, flipud=0.0, cache=False, amp=False, plots=False, val=False,
)
SCOPE = (
    "Provisional AI-reviewed consumed development checks only. Test.mp4 source "
    "provenance is unknown and related frames are used for training and checks. "
    "Phone panels are historical related development, and revised moments include "
    "training fit. No human verification or independent accuracy. No basket, "
    "ownership, placement, concealment or alert inference. Baseline unchanged."
)


def read(path):
    return json.loads(path.read_text())


def write_new(path, value):
    """Publish one JSON artifact atomically and refuse an existing artifact."""
    if path.exists():
        raise ValueError(f"Refusing overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def project(path):
    return str(path.resolve().relative_to(ROOT))


def member(name):
    path = (ROOT / name).resolve()
    path.relative_to(ROOT)
    if not path.is_file():
        raise ValueError(f"Missing input: {name}")
    return path


def stable_files(folder):
    return {
        project(p) for p in folder.rglob("*")
        if p.is_file() and p.suffix not in (".cache", ".pyc")
        and "__pycache__" not in p.parts
    }


def valid_boxes(boxes, width, height):
    for box in boxes:
        if len(box) != 4 or any(not math.isfinite(v) for v in box):
            raise ValueError("Nonfinite or malformed reference box")
        a, b, c, d = box
        if not 0 <= a < c <= width or not 0 <= b < d <= height:
            raise ValueError(f"Out-of-image reference box: {box}")


def labels_to_pixels(boxes):
    return [[(x-w/2)*480, (y-h/2)*480, (x+w/2)*480, (y+h/2)*480]
            for x, y, w, h in boxes]


def panels():
    original = read(TEST_RUN / "review/annotations.json")
    correction = read(DATA / "correction_review.json")
    if original.get("human_verified") is not False or correction.get("human_verified") is not False:
        raise ValueError("These references must remain marked provisional AI review")
    if correction.get("source") != project(TEST_SOURCE) or correction.get("source_sha256") != sha(TEST_SOURCE):
        raise ValueError("Correction review does not identify the unchanged Test.mp4")
    original_rows = []
    for r in original["frames"]:
        status = r["held_product_review"]
        if status not in ("accepted", "uncertain"):
            raise ValueError("Unexpected original reference status")
        valid_boxes(r["held_product"], 1280, 720)
        original_rows.append(dict(frame=r["frame"], panel="original10", status=status,
                                  boxes=r["held_product"], note=r["note"],
                                  provenance=project(TEST_RUN / "review/annotations.json")))
    additional = []
    for r in correction["frames"]:
        if r["role"] != "development_check":
            continue
        if r["status"] not in ("accepted", "uncertain"):
            raise ValueError("Unexpected additional reference status")
        valid_boxes(r["boxes"], 1280, 720)
        additional.append(dict(frame=r["frame"], panel="additional4", status=r["status"],
                               boxes=r["boxes"], note=r["note"],
                               provenance=project(DATA / "correction_review.json")))
    if len(original_rows) != 10 or {r["frame"] for r in additional} != {12, 24, 36, 204}:
        raise ValueError("Expected original 10 and fixed additional frames 12/24/36/204")
    test = original_rows + additional
    if len({r["frame"] for r in test}) != 14:
        raise ValueError("Duplicate Test reference frame")
    if not any(r["status"] == "accepted" and not r["boxes"] for r in test):
        raise ValueError("The frozen Test check must include accepted empty-hand negatives")
    revised = read(REVISED)
    runtime = [r for r in read(RUNTIME) if r["role"] == "check"]
    old_regression = read(REGRESSION)
    regression = [dict(index=r["index"], source=r["source"], frame=r["frame"],
                       project_image=project(REGRESSION_DATA / r["image"]),
                       pixel_boxes=labels_to_pixels(r["boxes"])) for r in old_regression]
    if len(regression) != 10:
        raise ValueError("Expected the unchanged 10-frame historical regression panel")
    return test, revised, runtime, regression


def validate_training(training, test, runtime, regression):
    if not training:
        raise ValueError("No training images")
    images = set()
    for r in training:
        image = DATA / r["image"]
        if image.resolve().parent != (DATA / "images/development").resolve():
            raise ValueError("All training images must be inside images/development")
        if image.name in images:
            raise ValueError("Duplicate training image")
        images.add(image.name)
        im = cv2.imread(str(image))
        if im is None or im.shape[:2] != (480, 480):
            raise ValueError(f"Training crop is not readable 480x480: {image}")
        valid_boxes(labels_to_pixels(r["boxes"]), 480, 480)
        label = DATA / Path(r["image"].replace("images/", "labels/", 1)).with_suffix(".txt")
        actual = []
        for line in label.read_text().splitlines():
            values = line.split()
            if len(values) != 5 or values[0] != "0":
                raise ValueError(f"Unexpected class or malformed YOLO label: {label}")
            actual.append([float(v) for v in values[1:]])
        if len(actual) != len(r["boxes"]) or any(abs(a-b) > 1e-8 for x, y in zip(actual, r["boxes"]) for a, b in zip(x, y)):
            raise ValueError(f"frames.json / YOLO label mismatch: {label}")
    if images != {p.name for p in (DATA / "images/development").iterdir() if p.is_file()}:
        raise ValueError("Unexpected unlisted training images")
    training_keys = {(r["source"], r["frame"]) for r in training}
    checks = {(project(TEST_SOURCE), r["frame"]) for r in test}
    checks |= {(r["source"], r["frame"]) for r in runtime + regression}
    if training_keys & checks:
        raise ValueError("An exact check frame entered training")


def input_paths(training, revised, runtime, regression):
    paths = stable_files(DATA) | stable_files(BASE_DATA)
    paths |= {project(p) for p in (
        WEIGHT, ROOT / "yolo11n.pt", TEST_SOURCE, TEST_RUN / "plan.json",
        TEST_RUN / "detections.json", TEST_RUN / "review/annotations.json",
        REVISED, RUNTIME, REGRESSION, Path(__file__).resolve(),
        ROOT / "scripts/run_real_product_runtime_v4.py",
        ROOT / "scripts/run_real_store_videos.py",
        ROOT / "scripts/report_real_store_video_run.py",
        ROOT / "scripts/finalize_real_product_ai_review.py",
        ROOT / "scripts/annotations/test_hand_handle_corrections_v1.json",
        ROOT / "scripts/prepare_hand_handle_correction_v1.py",
        ROOT / "scripts/train_held_product_overlap_v3.py",
    )}
    for r in training + revised + runtime + regression:
        paths.add(project(member(r["source"])))
    for r in runtime + regression:
        paths.add(project(member(r["project_image"])))
    for src in {r["source"] for r in revised}:
        paths.add(project(PHONE_RUN / Path(src).stem / "crop_proposals.csv"))
    return paths


def prepare():
    if OUT.exists():
        raise ValueError("Refusing overwrite: experiment already exists; select a later phase or --resume")
    for name in ("frames.json", "correction_review.json", "dataset_manifest.json"):
        if not (DATA / name).is_file():
            raise ValueError(f"Build and review the dataset first: {DATA/name}")
    training = read(DATA / "frames.json")
    test, revised, runtime, regression = panels()
    validate_training(training, test, runtime, regression)
    demo_plan = read(TEST_RUN / "plan.json")
    if demo_plan["source_sha256"] != sha(TEST_SOURCE) or demo_plan["weights"]["held_product"]["sha256"] != sha(WEIGHT):
        raise ValueError("Recorded Test windows/predictions do not belong to this source/baseline")
    frozen = {p: sha(member(p)) for p in sorted(input_paths(training, revised, runtime, regression))}
    config = dict(path=str(DATA), train="images/development", val="images/development", names={0: "held_product"})
    OUT.mkdir(parents=True)
    (OUT / "fit_only.yaml").write_text(yaml.safe_dump(config))
    write_new(OUT / "test_references.json", dict(human_verified=False, independent_evaluation=False,
              source=project(TEST_SOURCE), scope=SCOPE, frames=test))
    write_new(OUT / "phone_references.json", dict(revised=revised, runtime=runtime, regression=regression))
    for name in ("fit_only.yaml", "test_references.json", "phone_references.json"):
        p = OUT / name
        frozen[project(p)] = sha(p)
    plan = dict(
        schema_version=1, experiment="hand_handle_correction_v1", scope=SCOPE,
        training=TRAIN_KWARGS, training_images=len(training),
        training_reference_boxes=sum(len(r["boxes"]) for r in training),
        train_validation="val=train; any trainer validation is training fit only",
        warm_start=project(WEIGHT), baseline_sha256=sha(WEIGHT),
        checkpoint_selection="final last.pt only after exactly 20 epochs",
        inference=dict(confidence=0.25, nms_iou=0.5, global_merge_iou=0.5, imgsz=480,
                       device="cpu", threads=4, match_iou=0.5,
                       Test_windows="Exact recorded product_windows in sigmoix_test_demo_v1/detections.json",
                       phone_windows="Exact crop_proposals.csv in real_store_video_runs/run_10d0c16e",
                       matching="Confidence-ordered greedy one-to-one IoU >= 0.5"),
        gate=dict(
            Test_combined="Original + additional accepted Test frames: TP strictly increases AND FP strictly decreases",
            Test_original10="Original accepted Test frames: TP nondecreasing AND FP nonincreasing",
            Test_additional4="Additional accepted Test frames: TP nondecreasing AND FP nonincreasing",
            Test_negatives="At least one accepted empty-hand frame; negative-frame FP nonincreasing",
            revised="Historical revised phone panel TP nondecreasing AND FP nonincreasing",
            runtime="Historical runtime check panel TP nondecreasing AND FP nonincreasing",
            regression="Historical 10-frame regression panel TP nondecreasing AND FP nonincreasing",
            requirement="All requirements must pass; no parameter/checkpoint/threshold sweep",
        ),
        panels=dict(original_Test_total=10, additional_Test_total=4,
                    original_Test_scored=sum(r["status"] == "accepted" for r in test if r["panel"] == "original10"),
                    additional_Test_scored=sum(r["status"] == "accepted" for r in test if r["panel"] == "additional4"),
                    revised_phone=len(revised), runtime=len(runtime), regression=len(regression)),
        input_hashes=frozen, directory_memberships={project(DATA): sorted(stable_files(DATA)),
                                                   project(BASE_DATA): sorted(stable_files(BASE_DATA))},
        default_changed=False, site_changed=False, human_verified=False, independent_evaluation=False,
    )
    write_new(OUT / "plan.json", plan)
    print("Frozen plan saved before baseline inference or training.", flush=True)


def verify_inputs(plan):
    for folder, members in plan["directory_memberships"].items():
        if sorted(stable_files(ROOT / folder)) != members:
            raise ValueError(f"Frozen input directory membership changed: {folder}")
    for name, digest in plan["input_hashes"].items():
        if sha(member(name)) != digest:
            raise ValueError(f"Frozen input changed: {name}")
    if plan["training"] != TRAIN_KWARGS:
        raise ValueError("Runner training constants differ from the frozen plan")


def source_frames(wanted):
    raw = {}
    for src, frames in wanted.items():
        cap = cv2.VideoCapture(str(member(src)))
        if not cap.isOpened():
            raise ValueError(f"Cannot decode: {src}")
        try:
            for i in range(max(frames) + 1):
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"Decoder ended before requested frame {i}: {src}")
                if i in frames:
                    raw[(src, i)] = im
        finally:
            cap.release()
    return raw


def context():
    refs = read(OUT / "test_references.json")["frames"]
    phone = read(OUT / "phone_references.json")
    wanted = defaultdict(set)
    for r in refs:
        wanted[project(TEST_SOURCE)].add(r["frame"])
    for r in phone["revised"]:
        wanted[r["source"]].add(r["frame"])
    raw = source_frames(wanted)
    windows = defaultdict(list)
    for src in {r["source"] for r in phone["revised"]}:
        with (PHONE_RUN / Path(src).stem / "crop_proposals.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                frame = int(row["frame"])
                if frame in wanted[src]:
                    windows[(src, frame)].append([int(row[k]) for k in ("x1", "y1", "x2", "y2")])
    recorded = read(TEST_RUN / "detections.json")
    if (recorded["width"], recorded["height"]) != (1280, 720):
        raise ValueError("Test reference geometry changed")
    by_frame = {r["frame"]: r for r in recorded["frames"]}
    for r in refs:
        windows[(project(TEST_SOURCE), r["frame"])] = by_frame[r["frame"]]["product_windows"]
    for (src, frame), bounds in windows.items():
        h, w = raw[(src, frame)].shape[:2]
        valid_boxes(bounds, w, h)
        if any(c-a != 480 or d-b != 480 for a, b, c, d in bounds):
            raise ValueError("Recorded person-context window is not 480x480")
    return refs, phone, raw, windows, by_frame


def checkpoint():
    path = OUT / "training/weights/last.pt"
    log = OUT / "training/results.csv"
    if not path.is_file() or not log.is_file():
        raise ValueError("No completed final checkpoint; training artifacts have been preserved")
    with log.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 20 or [int(float(r["epoch"].strip())) for r in rows] != list(range(1, 21)):
        raise ValueError("Training has not completed exactly 20 epochs")
    return dict(path=project(path), sha256=sha(path), epochs=20, results_csv_sha256=sha(log))


def train(plan):
    if (OUT / "checkpoint.json").exists():
        if read(OUT / "checkpoint.json") != checkpoint():
            raise ValueError("Final checkpoint changed")
        print("Reusing the completed 20-epoch checkpoint.", flush=True)
        return
    if (OUT / "training").exists():
        # Recover a completed run if a later artifact write/check was interrupted.
        metadata = checkpoint()
        verify_inputs(plan)
        write_new(OUT / "checkpoint.json", metadata)
        return
    model = YOLO(str(WEIGHT))
    if model.names != {0: "held_product"}:
        raise ValueError("Warm start must have the single held_product class")
    model.train(data=str(OUT / "fit_only.yaml"), project=str(OUT), name="training", **TRAIN_KWARGS)
    metadata = checkpoint()
    write_new(OUT / "checkpoint.json", metadata)
    verify_inputs(plan)
    print("Saved the final checkpoint; held-out development is outside trainer validation.", flush=True)


def fresh_folder(parent, stem):
    index = 0
    while (parent / f"{stem}_{index:02}").exists():
        index += 1
    return parent / f"{stem}_{index:02}"


def infer_test(model, refs, raw, windows, recorded, folder, name):
    rows = []
    predictions_folder = folder / "test_frames"
    predictions_folder.mkdir(exist_ok=True)
    for r in refs:
        output = predictions_folder / f"{r['frame']:04}.json"
        if output.exists():
            rec = read(output)
            if rec["reference"] != r:
                raise ValueError("Saved frame prediction has different references")
            rows.append(rec)
            continue
        key = (project(TEST_SOURCE), r["frame"])
        im = raw[key]
        h, w = im.shape[:2]
        if (h, w) != (720, 1280):
            raise ValueError("Decoded Test geometry differs from references")
        bounds = windows[key]
        proposals = []
        per_window = []
        if bounds:
            results = model.predict([im[b:d, a:c] for a, b, c, d in bounds],
                                    conf=0.25, iou=0.5, imgsz=480,
                                    device="cpu", verbose=False)
            for bound, result in zip(bounds, results):
                a, b, c, d = bound
                data = result.boxes.data.cpu().numpy().copy()
                local = data.tolist()
                data[:, [0, 2]] += a
                data[:, [1, 3]] += b
                proposals.extend(data.tolist())
                per_window.append(dict(window=bound, crop_predictions=local,
                                       full_frame_predictions=data.tolist()))
        merged = []
        for a, b, c, d, confidence, cls in merge(proposals, conf=0.25, iou=0.5):
            box = [float(a), float(b), float(c), float(d)]
            # Same final clipping as the frozen original Test presentation runner.
            box[0] = max(0.0, min(box[0], w-1.0))
            box[1] = max(0.0, min(box[1], h-1.0))
            box[2] = min(float(w), max(box[0]+0.01, box[2]))
            box[3] = min(float(h), max(box[1]+0.01, box[3]))
            merged.append(dict(box=box, confidence=float(confidence), class_id=int(cls)))
        counts = score(r["boxes"], [(d["box"], d["confidence"]) for d in merged]) if r["status"] == "accepted" else None
        rec = dict(frame=r["frame"], reference=r, person_windows=bounds,
                   window_predictions=per_window, predictions=merged, counts=counts,
                   excluded_reason="Uncertain AI reference" if counts is None else None)
        if name == "baseline":
            historical = [d for d in recorded[r["frame"]]["detections"] if d["class"] == "held_product"]
            rec["recorded_baseline_predictions"] = historical
            historical_counts = score(r["boxes"], [(d["box"], d["confidence"]) for d in historical]) if counts is not None else None
            rec["recorded_baseline_counts"] = historical_counts
            if historical_counts != counts:
                raise ValueError(f"Baseline replay counts differ at Test frame {r['frame']}")
        overlay = im.copy()
        for a, b, c, d in r["boxes"]:
            cv2.rectangle(overlay, (round(a), round(b)), (round(c), round(d)), (0, 220, 255), 2)
        for det in merged:
            a, b, c, d = map(round, det["box"])
            cv2.rectangle(overlay, (a, b), (c, d), (50, 220, 80), 2)
            cv2.putText(overlay, f"{det['confidence']:.2f}", (a, max(15, b-5)), 0, 0.5, (50, 220, 80), 1)
        cv2.putText(overlay, f"{name} | frame {r['frame']} | AI development", (12, 24), 0, 0.65, (255, 255, 255), 2)
        if not cv2.imwrite(str(predictions_folder / f"{r['frame']:04}.jpg"), overlay):
            raise ValueError("Failed saving Test prediction overlay")
        write_new(output, rec)
        rows.append(rec)
    result = {}
    for title in ("original10", "additional4", "combined", "negatives"):
        if title == "negatives":
            selected = [r for r in rows if r["reference"]["status"] == "accepted" and not r["reference"]["boxes"]]
        else:
            selected = [r for r in rows if title == "combined" or r["reference"]["panel"] == title]
        scored = [r for r in selected if r["counts"] is not None]
        result[title] = dict(summary=total_scores(scored, "counts"), reviewed_frames=len(selected),
                             scored_frames=len(scored), excluded_uncertain_frames=[r["frame"] for r in selected if r["counts"] is None],
                             rows=scored)
    return dict(panels=result, all_frame_predictions=rows)


def evaluate_phase(plan, name):
    if name == "candidate":
        frozen_checkpoint = read(OUT / "checkpoint.json")
        if frozen_checkpoint != checkpoint():
            raise ValueError("Candidate checkpoint changed")
        weight = member(frozen_checkpoint["path"])
    else:
        weight = WEIGHT
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    identity = dict(model_path=project(weight), model_sha256=sha(weight), plan_sha256=sha(OUT / "plan.json"))
    if (folder / "identity.json").exists():
        if read(folder / "identity.json") != identity:
            raise ValueError("Existing predictions are for a different model/plan")
    else:
        write_new(folder / "identity.json", identity)
    result_file = OUT / f"{name}.json"
    if result_file.exists():
        print(f"Reusing completed {name} evaluation.", flush=True)
        return
    refs, phone, raw, windows, recorded = context()
    model = YOLO(str(weight))
    if model.names != {0: "held_product"}:
        raise ValueError("Evaluation model does not have the single held_product class")
    results = {}
    for panel in ("test", "revised", "runtime", "regression"):
        path = folder / f"{panel}.json"
        if path.exists():
            results[panel] = read(path)
            continue
        if panel == "test":
            result = infer_test(model, refs, raw, windows, recorded, folder, name)
        elif panel == "revised":
            result = runtime_original(model, phone[panel], raw, windows)
        else:
            overlays = fresh_folder(folder, panel + "_overlays")
            result = evaluate(model, phone[panel], overlays)
            result["overlay_folder"] = project(overlays)
        write_new(path, result)
        results[panel] = result
        print(f"Saved {name} {panel} evaluation.", flush=True)
    verify_inputs(plan)
    write_new(result_file, dict(identity=identity, results=results))


def report(plan):
    path = OUT / "report.json"
    if path.exists():
        print("Report already exists; completed artifacts preserved.", flush=True)
        return
    baseline = read(OUT / "baseline.json")["results"]
    candidate = read(OUT / "candidate.json")["results"]
    b, c = baseline["test"]["panels"]["combined"]["summary"], candidate["test"]["panels"]["combined"]["summary"]
    gates = dict(Test_combined=dict(passed=c["tp"] > b["tp"] and c["fp"] < b["fp"], baseline=b, candidate=c))
    for panel in ("original10", "additional4", "negatives"):
        br, cr = baseline["test"]["panels"][panel], candidate["test"]["panels"][panel]
        b, c = br["summary"], cr["summary"]
        passed = c["tp"] >= b["tp"] and c["fp"] <= b["fp"]
        if panel == "negatives":
            passed = passed and br["scored_frames"] > 0 and cr["scored_frames"] > 0
        gates["Test_"+panel] = dict(passed=passed, baseline=b, candidate=c)
    for panel in ("revised", "runtime", "regression"):
        b, c = baseline[panel]["summary"], candidate[panel]["summary"]
        gates[panel] = dict(passed=c["tp"] >= b["tp"] and c["fp"] <= b["fp"], baseline=b, candidate=c)
    passed = all(g["passed"] for g in gates.values())
    summary = {}
    for name, results in (("baseline", baseline), ("candidate", candidate)):
        summary[name] = {"Test_"+k: dict(v["summary"], scored_frames=v["scored_frames"],
                            excluded_uncertain_frames=v["excluded_uncertain_frames"])
                         for k, v in results["test"]["panels"].items()}
        summary[name].update({k: results[k]["summary"] for k in ("revised", "runtime", "regression")})
    verify_inputs(plan)
    if checkpoint() != read(OUT / "checkpoint.json"):
        raise ValueError("Candidate checkpoint changed before reporting")
    result = dict(status="complete", passes_gate=passed, default_changed=False, site_changed=False,
                  human_verified=False, independent_evaluation=False, scope=SCOPE,
                  source=project(TEST_SOURCE), source_sha256=sha(TEST_SOURCE),
                  plan_sha256=sha(OUT / "plan.json"), candidate=read(OUT / "checkpoint.json"),
                  input_hashes_verified=True, gates=gates, summary=summary,
                  baseline_results="baseline.json", candidate_results="candidate.json",
                  Test_raw_predictions="baseline/test_frames/*.json and candidate/test_frames/*.json",
                  notes="Original 10 and additional 4 Test references are reported separately; uncertain frames excluded from scoring. Baskets unchanged and not evaluated. No current baseline promotion.")
    write_new(path, result)
    artifacts = {project(p): sha(p) for p in OUT.rglob("*.json") if p.name != "verification.json"}
    write_new(OUT / "verification.json", dict(status="passed", epochs=20, input_hashes_verified=True,
              plan_sha256=sha(OUT / "plan.json"), result_artifact_sha256=artifacts,
              claim="Structural/input integrity verification, not independent detection accuracy."))
    cards = []
    for r in read(OUT / "test_references.json")["frames"]:
        frame = r["frame"]
        cards.append(f'<article><h2>Test frame {frame} — {html.escape(r["panel"])} / {html.escape(r["status"])}</h2>'
                     f'<p>{html.escape(r["note"])}</p><img src="baseline/test_frames/{frame:04}.jpg" alt="Baseline">'
                     f'<img src="candidate/test_frames/{frame:04}.jpg" alt="Candidate"></article>')
    (OUT / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Hand and handle correction experiment</title>'
        '<style>body{font:16px system-ui;margin:28px;background:#18212b;color:white}img{width:49%;max-width:640px}'
        'article{margin-top:32px}a{color:#baf38c}pre{white-space:pre-wrap}</style>'
        '<h1>Hand and basket-handle correction experiment</h1><p>' + html.escape(SCOPE) + '</p>'
        f'<p>Fixed improvement gate passed: <strong>{passed}</strong>. Current baseline unchanged.</p>'
        '<p>Baseline left; candidate right. Green: predictions. Yellow: provisional AI references. '
        'Confidence is a model score, not measured accuracy.</p><p><a href="report.json">Report</a> · '
        '<a href="plan.json">Frozen plan</a> · <a href="verification.json">Integrity verification</a></p><pre>'
        + html.escape(json.dumps(summary, indent=2)) + '</pre>' + ''.join(cards) + '\n')
    print(json.dumps(dict(passes_gate=passed, summary=summary), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "baseline", "train", "candidate", "report", "all"), default="all")
    parser.add_argument("--resume", action="store_true", help="Reuse the existing frozen plan for all; never overwrite artifacts")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    cv2.setNumThreads(4)
    if args.phase == "prepare":
        prepare()
        verify_inputs(read(OUT / "plan.json"))
        return
    if args.phase == "all":
        if OUT.exists():
            if not args.resume:
                raise ValueError("Experiment exists; use --resume to continue its frozen phases")
        else:
            prepare()
    plan = read(OUT / "plan.json")
    verify_inputs(plan)
    actions = ("baseline", "train", "candidate", "report") if args.phase == "all" else (args.phase,)
    for action in actions:
        verify_inputs(plan)
        if action == "train":
            train(plan)
        elif action == "report":
            report(plan)
        else:
            evaluate_phase(plan, action)
        verify_inputs(plan)


if __name__ == "__main__":
    main()
