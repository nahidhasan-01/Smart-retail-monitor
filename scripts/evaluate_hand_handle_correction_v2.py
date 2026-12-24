"""Versioned fixed postprocessing check; no training and no baseline/site changes.

V4 is evaluated without filtering. The already trained V1 candidate receives the
fixed nested-fragment filter within each 480px crop before global box merging.
An extra filtered-V4 result is diagnostic only. All checks are consumed AI-reviewed
development, and V1's report remains unchanged.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "4"

import cv2
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

import train_hand_handle_correction_v1 as v1
from product_nested_duplicates_v1 import (
    MIN_CONTAINMENT, MAX_AREA_RATIO, MIN_CONFIDENCE_GAP, filter_with_details,
)
from report_real_store_video_run import score, total_scores
from run_real_product_runtime_v4 import evaluate, runtime_original
from run_real_store_videos import merge, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/hand_handle_correction_v2"
V1 = ROOT / "outputs/experiments/hand_handle_correction_v1"
BASELINE = ROOT / "outputs/experiments/real_product_runtime_v4/training/weights/last.pt"
CANDIDATE = V1 / "training/weights/last.pt"
SCOPE = (
    "Consumed provisional AI-reviewed development only. V1 model plus a newly "
    "specified geometric fragment filter is compared against unfiltered V4. "
    "This is a post-hoc hypothesis tested as a separate fixed experiment, not a "
    "revision of V1 scores. Test.mp4 recording/generation provenance is unknown; "
    "related Test and phone frames appear in training and checks. No human "
    "verification, independent accuracy, ownership, placement or theft evidence. "
    "The rule may suppress a real small product projected inside a larger box."
)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    if path.exists():
        raise ValueError(f"Refusing overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def project(path):
    return str(path.resolve().relative_to(ROOT))


def prepare():
    if OUT.exists():
        raise ValueError("V2 experiment exists; select evaluate to resume its frozen inputs")
    prior = read(V1 / "plan.json")
    v1.verify_inputs(prior)
    if v1.checkpoint() != read(V1 / "checkpoint.json"):
        raise ValueError("V1 final trained checkpoint changed")
    refs = read(V1 / "test_references.json")["frames"]
    phone = read(V1 / "phone_references.json")
    hashes = dict(prior["input_hashes"])
    for p in (
        V1 / "plan.json", V1 / "report.json", V1 / "baseline.json", V1 / "candidate.json",
        V1 / "checkpoint.json", CANDIDATE, Path(__file__).resolve(),
        ROOT / "scripts/product_nested_duplicates_v1.py",
        ROOT / "tests/test_product_nested_duplicates.py",
    ):
        hashes[project(p)] = sha(p)
    plan = dict(
        experiment="hand_handle_correction_v2", scope=SCOPE,
        models=dict(baseline=dict(path=project(BASELINE), sha256=sha(BASELINE), filtered=False),
                    candidate=dict(path=project(CANDIDATE), sha256=sha(CANDIDATE), filtered=True),
                    baseline_filtered=dict(path=project(BASELINE), sha256=sha(BASELINE), filtered=True,
                                           diagnostic_only=True)),
        training="None; existing V1 final checkpoint unchanged",
        filter=dict(min_containment=MIN_CONTAINMENT, max_area_ratio=MAX_AREA_RATIO,
                    min_confidence_gap=MIN_CONFIDENCE_GAP, same_class=True,
                    location="Each YOLO result in 480px window, after local model NMS and before global NMS",
                    sweep="None; one policy frozen before fresh inference"),
        inference=prior["inference"], gate=prior["gate"], panels=prior["panels"],
        Test_reference_frames=[r["frame"] for r in refs],
        phone_panel_rows={k: len(rows) for k, rows in phone.items()},
        input_hashes=hashes, directory_memberships=prior["directory_memberships"],
        default_changed=False, site_changed=False, human_verified=False, independent_evaluation=False,
    )
    OUT.mkdir(parents=True)
    save(OUT / "plan.json", plan)
    print("V2 plan frozen before fresh inference; no training will run.", flush=True)


def verify(plan):
    for directory, members in plan["directory_memberships"].items():
        if sorted(v1.stable_files(ROOT / directory)) != members:
            raise ValueError(f"Input directory membership changed: {directory}")
    for name, digest in plan["input_hashes"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen V2 input changed: {name}")
    policy = plan["filter"]
    if (policy["min_containment"], policy["max_area_ratio"], policy["min_confidence_gap"]) != (MIN_CONTAINMENT, MAX_AREA_RATIO, MIN_CONFIDENCE_GAP):
        raise ValueError("Filter constants differ from frozen policy")


class TracedModel:
    """Adapt YOLO Results boxes and record every pre-global-merge crop result."""

    def __init__(self, model, filtered):
        self.model = model
        self.filtered = filtered
        self.rows = []
        self.active = None

    def begin_row(self, reference, windows):
        self.active = dict(reference=reference, windows=windows, calls=[])
        self.rows.append(self.active)

    def predict(self, *args, **kwargs):
        if self.active is None:
            raise ValueError("Inference trace requires a current row reference")
        results = self.model.predict(*args, **kwargs)
        windows = self.active["windows"]
        if len(results) != len(windows):
            raise ValueError("Prediction batch does not match recorded input windows")
        call = dict(call_index=len(self.active["calls"]), parameters=kwargs, windows=[])
        for window, result in zip(windows, results):
            raw = result.boxes.data.detach().cpu().numpy().copy()
            if raw.shape[1] != 6:
                raise ValueError("Expected plain detection rows with one held_product class")
            kept, removals = filter_with_details(raw) if self.filtered else (raw.copy(), [])
            call["windows"].append(dict(window=window, orig_shape=list(result.orig_shape),
                                         raw_predictions=raw.tolist(), kept_predictions=kept.tolist(),
                                         removed=removals, filter_applied=self.filtered))
            if self.filtered:
                result.boxes = Boxes(torch.as_tensor(kept, dtype=result.boxes.data.dtype,
                                                    device=result.boxes.data.device), result.orig_shape)
        self.active["calls"].append(call)
        return results

    def trace(self):
        return dict(filtered=self.filtered, coordinate_system="Raw/kept boxes are local input-crop xyxy",
                    processing="Local model NMS, fixed fragment filter if enabled, then downstream global merge",
                    rows=self.rows)


def test_check(model, refs, raw, windows, name, folder):
    rows = []
    images = folder / "test_overlays"
    images.mkdir()
    for ref in refs:
        frame = ref["frame"]
        key = (project(v1.TEST_SOURCE), frame)
        image = raw[key]
        h, w = image.shape[:2]
        bounds = windows[key]
        model.begin_row(ref, bounds)
        proposals = []
        if bounds:
            results = model.predict([image[b:d, a:c] for a, b, c, d in bounds],
                                    conf=0.25, iou=0.5, imgsz=480, device="cpu", verbose=False)
            for (a, b, c, d), result in zip(bounds, results):
                data = result.boxes.data.detach().cpu().numpy().copy()
                data[:, [0, 2]] += a
                data[:, [1, 3]] += b
                proposals.extend(data.tolist())
        predictions = []
        for a, b, c, d, confidence, cls in merge(proposals, conf=0.25, iou=0.5):
            box = [float(a), float(b), float(c), float(d)]
            box[0] = max(0.0, min(box[0], w-1.0))
            box[1] = max(0.0, min(box[1], h-1.0))
            box[2] = min(float(w), max(box[0]+0.01, box[2]))
            box[3] = min(float(h), max(box[1]+0.01, box[3]))
            predictions.append(dict(box=box, confidence=float(confidence), class_id=int(cls)))
        counts = score(ref["boxes"], [(d["box"], d["confidence"]) for d in predictions]) if ref["status"] == "accepted" else None
        rows.append(dict(frame=frame, reference=ref, person_windows=bounds,
                         predictions=predictions, counts=counts))
        overlay = image.copy()
        for a, b, c, d in ref["boxes"]:
            cv2.rectangle(overlay, (round(a), round(b)), (round(c), round(d)), (0, 220, 255), 2)
        for det in predictions:
            a, b, c, d = map(round, det["box"])
            cv2.rectangle(overlay, (a, b), (c, d), (50, 220, 80), 2)
            cv2.putText(overlay, f"{det['confidence']:.2f}", (a, max(15, b-5)), 0, 0.5, (50, 220, 80), 1)
        cv2.putText(overlay, f"{name} | {frame} | consumed AI development", (12, 24), 0, 0.6, (255, 255, 255), 2)
        if not cv2.imwrite(str(images / f"{frame:04}.jpg"), overlay):
            raise ValueError("Could not write Test overlay")
    panels = {}
    for title in ("original10", "additional4", "combined", "negatives"):
        if title == "negatives":
            selected = [r for r in rows if r["reference"]["status"] == "accepted" and not r["reference"]["boxes"]]
        else:
            selected = [r for r in rows if title == "combined" or r["reference"]["panel"] == title]
        scored = [r for r in selected if r["counts"] is not None]
        panels[title] = dict(summary=total_scores(scored, "counts"), reviewed_frames=len(selected),
                             scored_frames=len(scored), excluded_uncertain_frames=[r["frame"] for r in selected if r["counts"] is None],
                             rows=scored)
    return dict(panels=panels, all_frame_predictions=rows)


def phone_check(model, panel, refs, raw, windows, folder):
    rows = []
    for position, ref in enumerate(refs):
        if panel == "revised":
            bounds = windows[(ref["source"], ref["frame"])]
            model.begin_row(ref, bounds)
            row = runtime_original(model, [ref], raw, windows)["rows"][0]
        else:
            # Historical runtime and regression checks are fixed 480px image crops.
            model.begin_row(ref, [[0, 0, 480, 480]])
            row_folder = folder / f"{panel}_overlays" / f"{position:03}"
            row = evaluate(model, [ref], row_folder)["rows"][0]
            row["overlay"] = project(row_folder / f"{ref['index']}.jpg")
        rows.append(row)
    return dict(summary=total_scores(rows, "counts"), rows=rows)


def score_model(plan, name, refs, phone, raw, windows):
    result_path = OUT / f"{name}.json"
    if result_path.exists():
        print(f"Reusing completed {name} result.", flush=True)
        return read(result_path)
    info = plan["models"][name]
    model = YOLO(str(ROOT / info["path"]))
    if model.names != {0: "held_product"}:
        raise ValueError("Expected a single held_product class")
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    results = {}
    for panel in ("test", "revised", "runtime", "regression"):
        panel_path, trace_path = folder / f"{panel}.json", folder / f"{panel}_trace.json"
        if panel_path.exists() and trace_path.exists():
            results[panel] = read(panel_path)
            continue
        if panel_path.exists() or trace_path.exists():
            raise ValueError("Partial panel publication requires investigation; artifacts preserved")
        wrapper = TracedModel(model, info["filtered"])
        if panel == "test":
            result = test_check(wrapper, refs, raw, windows, name, folder)
        else:
            result = phone_check(wrapper, panel, phone[panel], raw, windows, folder)
        save(trace_path, wrapper.trace())
        save(panel_path, result)
        results[panel] = result
        removed = sum(len(window["removed"]) for row in wrapper.rows for call in row["calls"] for window in call["windows"])
        print(f"{name} {panel}: removed {removed} nested fragments; scores saved.", flush=True)
    result = dict(model=info, results=results)
    save(result_path, result)
    return result


def make_report(plan):
    all_results = {name: read(OUT / f"{name}.json")["results"] for name in plan["models"]}
    baseline, candidate = all_results["baseline"], all_results["candidate"]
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
    summary = {}
    for name, results in all_results.items():
        summary[name] = {"Test_"+k: dict(v["summary"], scored_frames=v["scored_frames"],
                            excluded_uncertain_frames=v["excluded_uncertain_frames"])
                         for k, v in results["test"]["panels"].items()}
        summary[name].update({k: results[k]["summary"] for k in ("revised", "runtime", "regression")})
    original_v1_baseline = read(V1 / "baseline.json")["results"]
    baseline_replay = all(baseline[p]["summary"] == original_v1_baseline[p]["summary"] for p in ("revised", "runtime", "regression"))
    baseline_replay = baseline_replay and all(
        baseline["test"]["panels"][p]["summary"] == original_v1_baseline["test"]["panels"][p]["summary"]
        for p in ("original10", "additional4", "combined", "negatives"))
    if not baseline_replay:
        raise ValueError("Unfiltered V4 baseline did not replay V1 scores")
    verify(plan)
    result = dict(status="complete", passes_gate=all(g["passed"] for g in gates.values()),
                  gates=gates, summary=summary, scope=SCOPE, training="None; V1 trained weight reused unchanged",
                  human_verified=False, independent_evaluation=False, default_changed=False, site_changed=False,
                  baseline_replay_matches_v1=True, input_hashes_verified=True,
                  plan_sha256=sha(OUT / "plan.json"), model_weights=plan["models"],
                  V1_report_preserved_sha256=sha(V1 / "report.json"),
                  trace_note="Every input crop for 48 revised phone, 14 Test, 5 runtime and 10 regression references has raw/kept/removed traces. Zero-window rows are explicitly recorded.",
                  diagnostic="baseline_filtered is exploratory diagnostic only; all primary gates compare candidate-filtered against unchanged unfiltered V4")
    save(OUT / "report.json", result)
    artifact_hashes = {project(p): sha(p) for p in OUT.rglob("*.json") if p.name != "verification.json"}
    save(OUT / "verification.json", dict(status="passed", no_training=True, input_hashes_verified=True,
         model_weights_verified=True, baseline_replay_matches_v1=True,
         result_artifact_sha256=artifact_hashes, claim="Integrity verification; all accuracy results are consumed development."))
    print(json.dumps(dict(passes_gate=result["passes_gate"], summary=summary), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "evaluate", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    cv2.setNumThreads(4)
    if args.phase in ("prepare", "all"):
        prepare()
    plan = read(OUT / "plan.json")
    verify(plan)
    if args.phase == "prepare":
        return
    if (OUT / "report.json").exists():
        print("Completed report preserved.", flush=True)
        return
    refs, phone, raw, windows, recorded = v1.context()
    for name in plan["models"]:
        verify(plan)
        score_model(plan, name, refs, phone, raw, windows)
        verify(plan)
    make_report(plan)
    verify(plan)


if __name__ == "__main__":
    main()
