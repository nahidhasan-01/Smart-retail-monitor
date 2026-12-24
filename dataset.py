"""Extract session-split frames, validate reviewed YOLO labels, and train a detector."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

CLASSES = ["person", "product", "basket", "shopping_cart", "backpack", "handbag"]


def prepare(manifest, destination, interval=1.0, limit=100):
    import cv2
    import yaml
    if not math.isfinite(interval) or interval <= 0 or limit <= 0:
        raise ValueError("Interval and frame limit must be positive")
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Manifest is empty")
    sessions, sources = {}, set()
    for row in rows:
        session, split = row["session_id"], row["split"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session) or split not in ("train", "val", "test"):
            raise ValueError("Use safe session IDs and train/val/test splits")
        if session in sessions and sessions[session] != split:
            raise ValueError(f"Session leakage: {session} appears in multiple splits")
        sessions[session] = split
        source = (manifest.parent / row["video"]).resolve()
        if not source.is_file() or source in sources:
            raise ValueError(f"Missing or repeated source: {source}")
        sources.add(source)
        row["source"] = source
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    # No labels are fabricated: a missing file must remain an annotation task.
    for clip_index, row in enumerate(rows):
        split = row["split"]
        image_dir = destination / "images" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        (destination / "labels" / split).mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(row["source"]))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Unreadable video/frame rate: {row['source']}")
            stride = max(1, round(interval * fps))
            index, saved = 0, 0
            while saved < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % stride == 0:
                    name = f"{row['session_id']}_c{clip_index:03d}_f{index:07d}.jpg"
                    target = image_dir / name
                    if not cv2.imwrite(str(target), frame):
                        raise OSError(f"Could not write {target}")
                    records.append(dict(image=target.relative_to(destination).as_posix(), session_id=row["session_id"], split=split, source=str(row["source"]), frame=index, time_seconds=index / fps))
                    saved += 1
                index += 1
            if not saved:
                raise ValueError(f"No readable frames: {row['source']}")
        finally:
            cap.release()
    config = dict(path=str(destination.resolve()), train="images/train", val="images/val", names=dict(enumerate(CLASSES)))
    if any(r["split"] == "test" for r in records):
        config["test"] = "images/test"
    (destination / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (destination / "frames.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Extracted {len(records)} frames to {destination}. Labels must be reviewed before training.")


def validate(root):
    import cv2
    import yaml
    config = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    if config.get("names") != dict(enumerate(CLASSES)):
        raise ValueError("Class IDs/names do not match the six-class Sigmoix schema")
    if Path(config.get("path", "")).resolve() != root.resolve():
        raise ValueError("data.yaml path does not match the dataset directory")
    for split in ("train", "val", "test"):
        if split in config and config[split] != f"images/{split}":
            raise ValueError(f"Unexpected {split} path in data.yaml")
    records = json.loads((root / "frames.json").read_text(encoding="utf-8"))
    known = {}
    sessions, sources = {}, {}
    for record in records:
        split = record["split"]
        relative = Path(record["image"])
        if split not in ("train", "val", "test") or relative.is_absolute() or relative.parts[:2] != ("images", split) or len(relative.parts) != 3:
            raise ValueError("Invalid image record")
        if record["image"] in known:
            raise ValueError("Duplicate image record")
        known[record["image"]] = record
        for mapping, key in ((sessions, record["session_id"]), (sources, record["source"])):
            if key in mapping and mapping[key] != split:
                raise ValueError("Session/source leakage between splits")
            mapping[key] = split
    hashes, counts = {}, {}
    for split in ("train", "val", "test"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        if split in ("train", "val") and not images:
            raise ValueError(f"No {split} images; use separate recording sessions")
        totals = [0] * len(CLASSES)
        for image in images:
            key = image.relative_to(root).as_posix()
            if key not in known:
                raise ValueError(f"Image missing provenance: {image.name}")
            frame = cv2.imread(str(image))
            if frame is None:
                raise ValueError(f"Corrupt image: {image}")
            digest = hashlib.sha256(frame.tobytes()).hexdigest()
            if digest in hashes and hashes[digest] != split:
                raise ValueError(f"Duplicate image across splits: {image.name}")
            hashes[digest] = split
            label = root / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise ValueError(f"Missing reviewed label: {label}")
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Expected class cx cy width height: {label}")
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if not 0 <= cls < len(CLASSES) or not all(math.isfinite(v) for v in (x, y, w, h)) or not (0 < w <= 1 and 0 < h <= 1 and w / 2 - 1e-6 <= x <= 1 - w / 2 + 1e-6 and h / 2 - 1e-6 <= y <= 1 - h / 2 + 1e-6):
                    raise ValueError(f"Invalid class or normalized bounding box: {label}")
                totals[cls] += 1
        stems = {image.stem for image in images}
        if any(label.stem not in stems for label in (root / "labels" / split).glob("*.txt")):
            raise ValueError(f"Orphan labels in {split}")
        counts[split] = dict(images=len(images), boxes=dict(zip(CLASSES, totals)))
    if any(not (root / name).is_file() for name in known):
        raise ValueError("Provenance references missing images")
    for name in ("person", "product", "basket", "backpack"):
        if any(counts[split]["boxes"][name] == 0 for split in ("train", "val")):
            raise ValueError(f"Pilot requires {name} examples in both train and val")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("destination", type=Path)
    prep.add_argument("--interval", type=float, default=1)
    prep.add_argument("--limit", type=int, default=100, help="Maximum frames per clip")
    for name in ("validate", "train"):
        sub = subs.add_parser(name)
        sub.add_argument("dataset", type=Path)
        if name == "train":
            sub.add_argument("--model", default="yolo11n.pt")
            sub.add_argument("--epochs", type=int, default=50)
            sub.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.manifest, args.destination, args.interval, args.limit)
    else:
        print(json.dumps(validate(args.dataset), indent=2))
        if args.command == "train":
            if args.epochs <= 0:
                raise ValueError("Epochs must be positive")
            from ultralytics import YOLO
            YOLO(args.model).train(data=str((args.dataset / "data.yaml").resolve()), epochs=args.epochs, device=args.device, imgsz=640, batch=4, workers=0, seed=42, project="outputs/training", name="retail")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
