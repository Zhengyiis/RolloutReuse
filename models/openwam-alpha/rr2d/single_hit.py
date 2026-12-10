"""Offline gap-one injection, with a dense reference on the same recorded requests."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

from .controller import Controller


def choose_single(self, step, sigma, fp, steps):
    if self.c in (1, 2, 3, 4) and step == 1:
        entry = self.latest
        if entry is None or (entry.c, entry.k) != (self.c, 0):
            raise RuntimeError("Missing dense step-zero source")
        return entry, "step", {"reason": "offline_single_hit", "age": 1}
    return None, "full", {"reason": "dense_control"}


def main():
    import argparse
    from . import paired
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "ckpt", "config", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if int((args.capture / "horizon.txt").read_text()) != 16:
        parser.error("These candidates require horizon 16")
    argv = ["rr2d.paired", "--episode", "1", "--plans", "5", "--mode", "cross_step"]
    for key, value in vars(args).items():
        argv.extend(["--" + key, str(value)])
    with patch.object(sys, "argv", argv), patch.object(Controller, "choose", choose_single):
        paired.main()
    def read(name):
        return [json.loads(s) for s in (args.out / name).read_text().splitlines()]
    plans = [r for r in read("decisions.jsonl") if r["kind"] == "plan"]
    outputs = read("paired.jsonl")
    if len(plans) != 5 or len(outputs) != 5:
        raise RuntimeError("Expected five recorded planning calls")
    for i, (p, r) in enumerate(zip(plans, outputs)):
        hits = int(i > 0)
        if (p["chunk"], p["full_count"], p["step_count"], p["chunk_count"], r["tick"]) != (i, 10-hits, hits, 0, 16*i):
            raise RuntimeError("Unexpected execution counts or tick")
        prefix = r["velocity_rmse"][:1 if hits else 10]
        if any(value for pair in prefix for value in pair) or (not hits and r["chunk_rmse"] != 0):
            raise RuntimeError("Replay diverged before injection")
        print(f"chunk={i} hits={hits} prefix_rmse={r['prefix_rmse']:.6g} chunk_rmse={r['chunk_rmse']:.6g}")


if __name__ == "__main__":
    main()
