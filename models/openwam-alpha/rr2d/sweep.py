"""Prepare and run matched OpenWAM LIBERO policy sweeps from the repo root."""
import argparse
import copy
import csv
import json
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def load(path):
    return json.loads(path.read_text())


def init(a):
    """Write matched policies: dense, C3ache-style fixed schedules, each axis alone and RR2D."""
    base = load(a.base)
    configs = {}
    def add(name, mode, **changes):
        cfg = copy.deepcopy(base)
        for key, value in changes.items():
            if isinstance(value, dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
        configs[name] = {"mode": mode, "config": cfg}
    add("baseline", "baseline")
    # Fixed schedules without a sigma-mass limit: every step before the protected tail is cached.
    for cached, tail in ((7, 3), (8, 2)):
        for refresh in (4, 8):
            add(f"c3ache_s{cached}_t{refresh}", "cross_chunk", last_steps=tail,
                max_age={"chunk": refresh}, budget={"chunk": [1.0, 1.0]})
    add("cross_step", "cross_step")
    add("fixed_2d", "fixed_2d")
    add("adaptive_2d", "adaptive_2d")
    for budget in a.budgets:
        low = min(base["budget"]["chunk"][0], budget)
        add(f"adaptive_b{budget:g}", "adaptive_2d", budget={"chunk": [low, budget]})
    with a.spec.open("x") as f:
        json.dump(configs, f, indent=2)


def run(a):
    configs = load(a.spec)
    names = a.policies or list(configs)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(configs={n: configs[n] for n in names}, episodes=a.episodes,
                    horizon=a.horizon, suites=a.suites, tasks=a.tasks)
    path = a.out / "manifest.json"
    if path.exists() and load(path) != manifest:
        raise SystemExit("Settings changed. Choose a fresh output directory.")
    path.write_text(json.dumps(manifest, indent=2))
    summary = []
    for i, (suite, task) in enumerate((s, t) for s in a.suites for t in a.tasks):
        task_dir = a.out / f"{suite}-task{task}"
        task_dir.mkdir(exist_ok=True)
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            dest = task_dir / name
            cfg = task_dir / (name + ".json")
            cfg.write_text(json.dumps(configs[name]["config"], indent=2))
            if not (dest / "COMPLETE").exists():
                if dest.exists():
                    dest.rename(task_dir / f"{name}.interrupted-{time.time_ns()}")
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                env = dict(os.environ, PORT=str(port), RR_CONFIG=str(cfg.resolve()),
                           RR_MODE=configs[name]["mode"], RR_DETAIL="0", SUITE=suite,
                           TASK_ID=str(task), EPISODES=str(a.episodes))
                subprocess.run(["bash", "rr2d/evaluate.sh", str(a.horizon), str(dest)],
                               env=env, check=True)
            result = load(dest / "results.json")
            plans = [r for line in (dest / "decisions.jsonl").open()
                     if (r := json.loads(line))["kind"] == "plan"]
            if len(result["trials"]) != a.episodes or len({r["episode"] for r in plans}) != a.episodes:
                raise RuntimeError(f"Incomplete episodes in {dest}")
            (dest / "COMPLETE").touch()
            steady = [r["wall_ms"] for r in plans if r["chunk"] > 0]
            summary.append(dict(suite=suite, task=task, policy=name, trials=a.episodes,
                                successes=result["successes"], plans=len(plans),
                                step_hits=sum(r["step_count"] for r in plans),
                                chunk_hits=sum(r["chunk_count"] for r in plans),
                                steady_plan_ms=statistics.mean(steady) if steady else None,
                                planning_s_per_episode=sum(r["wall_ms"] for r in plans)/1000/a.episodes))
    with (a.out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--budgets", type=float, nargs="+", default=[],
                   help="Additional adaptive policies with this low-risk chunk budget (sigma mass)")
    p = sub.add_parser("run")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES)
    p.add_argument("--tasks", type=int, choices=range(10), nargs="+", default=list(range(10)))
    p.add_argument("--policies", nargs="+")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--horizon", type=int, choices=[8, 16, 32], default=16)
    args = parser.parse_args()
    (init if args.command == "init" else run)(args)
