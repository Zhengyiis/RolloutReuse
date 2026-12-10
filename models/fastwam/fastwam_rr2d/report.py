"""Summarize completed single-GPU FastWAM tasks and dense characterization traces."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def table(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    pairs = defaultdict(list)
    for marker in sorted(args.root.rglob("COMPLETE")):
        with marker.with_name("decisions.jsonl").open() as stream:
            run = json.loads(next(stream))
            key = (run["mode"], run.get("kv_mode","off"), run.get("kv_refresh","split"), run.get("text_cache","off"), run["paired"], run["detail"], run["steps"], run["replan_steps"])
            plans, outcomes = [], []
            for line in stream:
                r = json.loads(line)
                if r["kind"] == "pair":
                    pairs[r["axis"], r["gap"]].append((r["error"], r["cosine"]))
                elif r["kind"] == "plan":
                    plans.append(r)
                elif r["kind"] == "episode":
                    outcomes.append(r["success"])
            groups[key].append((plans, outcomes))
    if not groups:
        parser.error("No COMPLETE tasks under the supplied root")
    summary = []
    for (mode, kv_mode, refresh, text, paired, detail, steps, replan), tasks in groups.items():
        plans = [p for ps, _ in tasks for p in ps]
        outcomes = [v for _, vs in tasks for v in vs]
        times = [p["wall_ms"] for p in plans if p["chunk"] > 0]
        total = len(plans) * steps
        refreshes = [p["refresh"] for p in plans if p.get("refresh")]
        summary.append(dict(mode=mode, kv_mode=kv_mode, kv_refresh=refresh, text_cache=text,
                            text_hits=sum(p.get("text_hits",0) for p in plans),
                            kv_static_hits=sum(p.get("static_hits",0) for p in plans),
                            kv_plan_hits=sum(p.get("plan_hits",0) for p in plans),
                            projected_tokens=sum(p.get("projected_tokens",0) for p in plans) if kv_mode != "off" else "",
                            paired=paired, detail=detail, steps=steps, replan=replan,
                            tasks=len(tasks), successes=sum(outcomes), episodes=len(outcomes),
                            plans=len(plans), step_fraction=sum(p["step"] for p in plans)/total,
                            chunk_fraction=sum(p["cross_chunk"] for p in plans)/total,
                            mean_risk=np.mean([p["risk"] for p in plans if "risk" in p]) if any("risk" in p for p in plans) else "",
                            **{"refresh_"+why: refreshes.count(why)/len(plans) for why in ("event","age","drift")},
                            mean_steady_ms=np.mean(times) if times else "",
                            p95_steady_ms=np.percentile(times,95) if times else "",
                            prefix_rmse_mean=np.mean([p["prefix_rmse"] for p in plans]) if paired else ""))
    table(args.out / "evaluation.csv", summary)
    if pairs:
        rows = []
        for (axis, gap), values in sorted(pairs.items()):
            errors, cosines = np.asarray(values).T
            rows.append(dict(axis=axis, gap=gap, samples=len(errors), median_cos=np.median(cosines),
                             median_error=np.median(errors), p95_error=np.percentile(errors,95)))
        table(args.out / "redundancy.csv", rows)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(layout="constrained")
        for dim in ("chunk", "step"):
            data = [r for r in rows if r["axis"] == dim]
            if data:
                ax.plot([r["gap"] for r in data], [r["p95_error"] for r in data], "o-", label=dim)
        ax.set(xlabel="Distance along reuse axis", ylabel="95th percentile sampled residual relative L2")
        ax.legend()
        fig.savefig(args.out / "redundancy.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
