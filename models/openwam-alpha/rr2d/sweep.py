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


def fit_step(trace, budget):
    rows = [json.loads(line) for line in trace.open()]
    episode = min(r["episode"] for r in rows if r["kind"] == "pair")
    pairs = [r for r in rows if r["kind"] == "pair" and r["episode"] == episode
             and r["axis"] == "step" and r["gap"] == 1 and r["chunk"] > 0
             and 1 <= r["k"] <= 7]
    choices = []
    for cosine in (.95, .98, .99, .999):
        for deviation in (1, 1.5, 2, 2.5, 3, 4, 5):
            errors = sorted(max(r["video_error"], r["action_error"]) for r in pairs
                            if r["cos"] >= cosine and r["dev"] <= deviation)
            if len(errors) >= 10:
                from math import ceil
                p95 = errors[ceil(.95 * len(errors)) - 1]
                if p95 <= budget:
                    choices.append((len(errors), -p95, cosine, -deviation))
    return max(choices) if choices else None


def init(a):
    base = load(a.base)
    configs = {}
    def add(name, mode, last, age, cos, dev):
        cfg = copy.deepcopy(base)
        cfg.update(first_steps=1, last_steps=last)
        cfg["max_age"].update(step=age, chunk=1)
        cfg["thresholds"]["step"] = [cos, cos, dev, dev]
        configs[name] = {"mode": mode, "config": cfg}
    add("baseline", "baseline", 8, 2, .95, 1.5)
    add("k1", "cross_step", 8, 2, .95, 1.5)
    add("wider_window", "cross_step", 2, 2, .95, 1.5)
    add("aggressive", "cross_step", 2, 3, .95, 4)
    configs["aggressive"]["config"]["max_sigma_gap"] = .30
    for budget in a.budgets:
        if not a.trace:
            raise SystemExit("--budgets requires --trace")
        fit = fit_step(a.trace, budget)
        name = f"budget_{budget:g}"
        n, neg_p95, cos, neg_dev = fit or (0, 0, .95, -1)
        add(name, "cross_step", 2, 2 if fit else 1, cos, -neg_dev)
        configs[name]["config"]["trace_error_budget"] = budget
        print(f"{name}: accepted={n} training pairs, p95={-neg_p95 if fit else None}, gate={cos}/{-neg_dev}, enabled={bool(fit)}")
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
    p.add_argument("--trace", type=Path)
    p.add_argument("--budgets", type=float, nargs="+", default=[])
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
