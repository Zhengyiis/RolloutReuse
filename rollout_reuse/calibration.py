"""Fit risk scales and reuse limits from dense traces. Calibration only tightens the settings."""
from collections import defaultdict

import numpy as np

MIN_PAIRS = 10


def fit(cfg, chunks, pairs, steps):
    """Tighten ``cfg`` in place from per-plan change statistics and (gap, step, error) pairs."""
    later = [r for r in chunks if r["chunk"] > 0]
    if not later:
        raise ValueError("Calibration needs episodes with at least two plans")
    # The active fraction is often zero; keep a floor so a single moving token is not maximal.
    for name, column, floor in (("active", "active", 0.02), ("obs", "obs_change", 1e-5),
                                ("translation", "translation", 1e-5), ("rotation", "rotation", 1e-5)):
        cfg["scale"][name] = max(floor, float(np.percentile([r[column] for r in later], 95)))
    # Gripper motion is rare, so its percentile can collapse to sensor noise. Anchor both
    # thresholds on the largest observed swing instead.
    grip = [r["gripper"] for r in later]
    p95, swing = float(np.percentile(grip, 95)), float(max(grip))
    cfg["scale"]["gripper"] = max(1e-5, p95, 0.25 * swing)
    cfg["gripper_event"] = max(1e-5, p95, 0.5 * swing)

    limit = cfg["residual_error_limit"]
    report = []

    def typical(errors):
        return len(errors) >= MIN_PAIRS and float(np.median(errors)) <= limit

    # Trailing steps whose cross-chunk residual is not reusable stay protected.
    by_step = defaultdict(list)
    for gap, k, error in pairs["chunk"]:
        if gap == 1:
            by_step[k].append(error)
    tail = 0
    for k in reversed(range(steps)):
        if typical(by_step[k]):
            break
        tail += 1
    cfg["last_steps"] = max(cfg["last_steps"], tail)
    first, last = cfg["first_steps"], steps - cfg["last_steps"]
    for axis in ("step", "chunk"):
        by_gap = defaultdict(list)
        for gap, k, error in pairs[axis]:
            if first <= k < last:
                by_gap[gap].append(error)
        age, usable = 1, True
        for gap in sorted(by_gap):
            errors = by_gap[gap]
            # An age limit covers every smaller gap, so stop at the first unusable one.
            usable = usable and typical(errors)
            report.append(dict(axis=axis, gap=int(gap), pairs=len(errors), median=float(np.median(errors)),
                               p90=float(np.percentile(errors, 90)), usable=usable))
            if usable:
                age = int(gap) + 1
        cfg["max_age"][axis] = min(cfg["max_age"][axis], age)
    return report
