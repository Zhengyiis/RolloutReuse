"""Fit initial gates on dense FastWAM traces from designated calibration tasks."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace_root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    chunks, candidates = [], {"step": [], "chunk": []}
    cfg = None
    for marker in sorted(args.trace_root.rglob("COMPLETE")):
        with marker.with_name("decisions.jsonl").open() as stream:
            run = json.loads(next(stream))
            if run["mode"] != "trace":
                continue
            if cfg is not None and cfg != run["settings"]:
                raise ValueError("Use traces collected with the same settings")
            cfg = run["settings"]
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "decision" and row["k"] == 0:
                    chunks.append(row)
                if row["kind"] == "pair" and cfg["first_steps"] <= row["k"] < run["steps"]-cfg["last_steps"]:
                    candidates[row["axis"]].append((row["input_cos"], row["dev"], row["error"]))
    if not chunks:
        cli.error("Collect trace runs with RR_DETAIL=1 first")
    for name, column in (("scene","scene"), ("obs","obs_change"), ("translation","translation"),
                         ("rotation","rotation"), ("gripper","gripper")):
        cfg["scale"][name] = max(1e-5, float(np.percentile([r[column] for r in chunks], 95)))
    cfg["gripper_event"] = cfg["scale"]["gripper"]
    for axis, values in candidates.items():
        best = 0
        if values:
            cosines, deviations, errors = np.asarray(values).T
            for cos in (.95,.98,.99,.999):
                for dev in (.05,.1,.25,.5,1.):
                    accepted = errors[(cosines >= cos) & (deviations <= dev)]
                    if len(accepted) >= 10 and len(accepted) > best and np.percentile(accepted,95) <= cfg["trace_error_budget"]:
                        best = len(accepted)
                        cfg["thresholds"][axis] = [cos, .9999, dev/4, dev]
        if not best:
            cfg["max_age"][axis] = 1
        print(axis, "accepted calibration pairs:", best)
    with args.output.open("x") as stream:
        json.dump(cfg, stream, indent=2)


if __name__ == "__main__":
    main()
