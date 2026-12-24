"""Fixed suppression of small, lower-confidence fragments inside product boxes.

This geometric heuristic cannot distinguish every projected/occluded real object.
Use only as the explicitly evaluated postprocessing policy, before global merging.
Rows are [x1, y1, x2, y2, confidence, class_id]; input order is preserved.
"""

import numpy as np

MIN_CONTAINMENT = 0.98
MAX_AREA_RATIO = 0.5
MIN_CONFIDENCE_GAP = 0.25


def filter_with_details(detections):
    """Return retained N×6 rows and an auditable reason for each removed row."""
    rows = np.asarray(detections, dtype=np.float64)
    if rows.size == 0:
        if rows.ndim > 2 or (rows.ndim == 2 and rows.shape[1] != 6):
            raise ValueError("Expected detection rows with six columns")
        return np.empty((0, 6), dtype=np.float64), []
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError("Expected N×6 xyxy/confidence/class detection rows")
    if not np.isfinite(rows).all():
        raise ValueError("Detection rows must be finite")
    if (rows[:, 2] <= rows[:, 0]).any() or (rows[:, 3] <= rows[:, 1]).any():
        raise ValueError("Detection boxes must have positive area")
    if ((rows[:, 4] < 0) | (rows[:, 4] > 1)).any():
        raise ValueError("Detection confidence must be between zero and one")
    if (rows[:, 5] < 0).any() or (rows[:, 5] != np.floor(rows[:, 5])).any():
        raise ValueError("Class IDs must be nonnegative integers")
    areas = (rows[:, 2]-rows[:, 0]) * (rows[:, 3]-rows[:, 1])
    removed = []
    for i, small in enumerate(rows):
        witnesses = []
        for j, outer in enumerate(rows):
            if i == j or small[5] != outer[5]:
                continue
            gap = outer[4]-small[4]
            ratio = areas[i]/areas[j]
            if gap < MIN_CONFIDENCE_GAP or ratio > MAX_AREA_RATIO:
                continue
            intersection = (max(0.0, min(small[2], outer[2])-max(small[0], outer[0]))
                            * max(0.0, min(small[3], outer[3])-max(small[1], outer[1])))
            containment = intersection/areas[i]
            if containment >= MIN_CONTAINMENT:
                witnesses.append((j, gap, ratio, containment))
        if witnesses:
            # The witness selection is independent of detection input ordering.
            j, gap, ratio, containment = max(witnesses, key=lambda v: tuple(rows[v[0], 4:]) + tuple(rows[v[0], :4]))
            removed.append(dict(index=i, containing_index=j, confidence_gap=float(gap),
                                area_ratio=float(ratio), containment=float(containment),
                                row=small.tolist(), containing_row=rows[j].tolist()))
    indices = {r["index"] for r in removed}
    return rows[[i for i in range(len(rows)) if i not in indices]].copy(), removed


def suppress_nested_duplicates(detections):
    """Retain input order while removing only rows satisfying the fixed policy."""
    return filter_with_details(detections)[0]
