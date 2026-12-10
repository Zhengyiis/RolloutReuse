"""Fit risk scales and reuse limits on dense FastWAM traces from designated calibration tasks."""
import argparse
import json
from pathlib import Path

from rollout_reuse.calibration import fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace_root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    chunks, pairs = [], {"step": [], "chunk": []}
    cfg = steps = None
    for marker in sorted(args.trace_root.rglob("COMPLETE")):
        with marker.with_name("decisions.jsonl").open() as stream:
            run = json.loads(next(stream))
            if run["mode"] != "trace":
                continue
            if cfg is not None and (cfg != run["settings"] or steps != run["steps"]):
                raise ValueError("Use traces collected with the same settings and step count")
            cfg, steps = run["settings"], run["steps"]
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "plan":
                    chunks.append(row)
                elif row["kind"] == "pair":
                    pairs[row["axis"]].append((row["gap"], row["k"], row["error"]))
    if not chunks:
        cli.error("No completed trace runs under the supplied root")
    for row in fit(cfg, chunks, pairs, steps):
        print("{axis:5s} gap {gap}: {pairs:5d} pairs, median error {median:.3f}, p90 {p90:.3f}, usable={usable}".format(**row))
    print("max_age", cfg["max_age"], "last_steps", cfg["last_steps"], "scale", cfg["scale"],
          "gripper_event", cfg["gripper_event"])
    with args.output.open("x") as stream:
        json.dump(cfg, stream, indent=2)


if __name__ == "__main__":
    main()
