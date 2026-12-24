"""Run the Sigmoix detection/tracking baseline on a local video."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to a recorded video")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained or custom weights")
    parser.add_argument("--person-model", help="Optional separate person detector alongside custom product weights")
    parser.add_argument("--imgsz", type=int, default=640, help="Detection input size; use 960 for the product pilot")
    parser.add_argument("--person-crops", action="store_true", help="Refine small products around detected people; product tracking is disabled")
    parser.add_argument("--person-tiles", action="store_true", help="Use overlapping 256-pixel views inside each person crop")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cpu", help="cpu, or CUDA device such as 0")
    parser.add_argument("--tracker", choices=["bytetrack.yaml", "botsort.yaml"], default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-frames", type=int, help="Optional short smoke-test limit")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Video does not exist: {args.source}")
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    if args.person_crops and not args.person_model:
        parser.error("--person-crops requires --person-model")
    if args.person_crops and args.device != 'cpu':
        parser.error("Person-crop refinement currently uses CPU")
    if args.person_tiles and not args.person_crops:
        parser.error("--person-tiles requires --person-crops")
    return args


def main():
    args = parse_args()
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: python -m pip install -r requirements.txt") from exc

    model = YOLO(args.model)
    person_model = YOLO(args.person_model) if args.person_model else None
    person_classes = [k for k,v in person_model.names.items() if v == 'person'] if person_model else []
    if person_model and not person_classes:
        raise ValueError('The separate person model must have a person class')
    capture = cv2.VideoCapture(str(args.source))
    writer = None
    started = time.perf_counter()
    frame_count = 0
    detection_count = 0
    class_counts = Counter()
    retail_classes = ["person", "product", "basket", "shopping_cart", "backpack", "handbag"]
    track_ids = set()
    run_dir = None
    print("Processing video. Placement events are not evaluated yet.", flush=True)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {args.source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Video has no valid frame rate; convert it to a constant-frame-rate MP4 first.")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Video contains no readable frames")
        args.output.mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        run_dir = args.output / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        run_dir.mkdir()
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(run_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot create MP4 output with the mp4v codec")
        with (run_dir / "detections.csv").open("w", newline="", encoding="utf-8") as handle:
            rows = csv.writer(handle)
            rows.writerow(["frame", "time_seconds", "track_id", "class", "confidence", "x1", "y1", "x2", "y2"])
            while ok:
                if person_model:
                    person_result = person_model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, device=args.device, classes=person_classes, imgsz=640, verbose=False)[0]
                if args.person_crops:
                    from scripts.product_inference import predict_with_person_crops
                    result = predict_with_person_crops(model, frame, person_result.boxes.xyxy.cpu().numpy(), args.conf, args.imgsz, tiled=args.person_tiles)
                else:
                    result = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, device=args.device, imgsz=args.imgsz, verbose=False)[0]
                results = [('product' if person_model else 'primary', result)]
                if person_model:
                    results.append(('person', person_result))
                for stream, detection in results:
                    for box in detection.boxes:
                        raw_id = int(box.id.item()) if box.id is not None else None
                        track_id = f'{stream}:{raw_id}' if person_model and raw_id is not None else raw_id
                        if track_id is not None:
                            track_ids.add(track_id)
                        rows.writerow([frame_count, round(frame_count / fps, 4), track_id, detection.names[int(box.cls.item())], round(float(box.conf.item()), 4), *box.xyxy[0].tolist()])
                        detection_count += 1
                        class_counts[detection.names[int(box.cls.item())]] += 1
                annotated = result.plot(line_width=1 if person_model else 2, labels=not person_model, conf=False)
                if person_model:
                    annotated = person_result.plot(img=annotated, line_width=2, conf=False)
                heading = "PRODUCT + PERSON DETECTION - placement not evaluated" if person_model else "DETECTION BASELINE - placement not evaluated"
                cv2.putText(annotated, heading, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
                writer.write(annotated)
                frame_count += 1
                if frame_count % 25 == 0:
                    print(f"Processed {frame_count} frames", flush=True)
                if args.max_frames and frame_count >= args.max_frames:
                    break
                ok, frame = capture.read()
        elapsed = time.perf_counter() - started
        summary = dict(source=str(args.source.resolve()), model=args.model, tracker=args.tracker, device=args.device, source_fps=fps, frames_processed=frame_count, detections=detection_count, unique_track_ids=len(track_ids), elapsed_seconds=round(elapsed, 2), processing_fps=round(frame_count / elapsed, 2), placement_evaluation="not implemented", timestamp_basis="frame index / nominal FPS; use constant-frame-rate video")
        summary["detections_by_class"] = dict(class_counts)
        summary["person_model"] = args.person_model
        summary["person_crop_refinement"] = args.person_crops
        summary["person_tiles"] = args.person_tiles
        summary["product_tracking"] = not args.person_crops
        summary["input_size"] = args.imgsz
        summary["track_id_format"] = 'model prefix plus ID' if person_model else 'integer ID'
        supported_classes = set(model.names.values()) | ({'person'} if person_model else set())
        summary["retail_class_coverage"] = {name: {"supported_by_model": name in supported_classes, "detection_count": class_counts[name]} for name in retail_classes}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        report = ["# Detection coverage", "", "Counts are detections across frames, not unique objects or accuracy measurements.", "Exact class names are checked; custom model names must match the annotation plan.", "", "| Retail class | In model vocabulary | Detections |", "|---|---|---:|"]
        for name, coverage in summary["retail_class_coverage"].items():
            report.append(f"| {name} | {'yes' if coverage['supported_by_model'] else 'no — custom training needed'} | {coverage['detection_count']} |")
        report += ["", "Zero detections do not prove an object is absent. Review the source video and labels.", "Placement recognition and alerts are not implemented."]
        (run_dir / "coverage.md").write_text("\n".join(report), encoding="utf-8")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    print(f"Saved results to {run_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
