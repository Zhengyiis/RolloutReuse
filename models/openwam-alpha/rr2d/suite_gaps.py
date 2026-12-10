"""Collect dense gap grids and draw four equally task-weighted LIBERO figures."""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import sweep


def task_cells(path, episodes):
    cells = [[[] for _ in range(6)] for _ in range(6)]
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "gap_pair":
                v, a = row["video_error"], row["action_error"]
                if not np.isfinite([v, a]).all():
                    raise ValueError(f"Nonfinite gap error in {path}")
                cells[row["dk"]][row["dc"]].append(max(v, a))
                seen.add(row["episode"])
    if len(seen) != episodes:
        raise ValueError(f"{path} has gap measurements for {len(seen)} of {episodes} episodes")
    return cells


def plot(root):
    meta = json.loads((root / "manifest.json").read_text())
    output = root / "figures"
    output.mkdir(exist_ok=True)
    grids = {}
    with (output / "task-cells.csv").open("w") as table:
        writer = csv.writer(table)
        writer.writerow(["suite", "task", "dk", "dc", "pairs", "task_median"])
        for suite in meta["suites"]:
            tasks = []
            for task in meta["tasks"]:
                folder = root / f"{suite}-task{task}" / "trace"
                cells = task_cells(folder / "decisions.jsonl", meta["episodes"])
                grid = np.full((6, 6), np.nan)
                for k, line in enumerate(cells):
                    for c, values in enumerate(line):
                        if values:
                            grid[k, c] = np.median(values)
                        writer.writerow([suite, task, k, c, len(values), grid[k, c]])
                tasks.append(grid)
            grids[suite] = np.stack(tasks)

    panels = {}
    for suite, tasks in grids.items():
        median = np.full((6, 6), np.nan)
        sd = median.copy()
        count = np.isfinite(tasks).sum(axis=0)
        for k, c in np.ndindex(6, 6):
            vals = tasks[:, k, c]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                median[k, c] = np.median(vals)
            if len(vals) > 1:
                sd[k, c] = np.std(vals, ddof=1)
        panels[suite] = (median, sd, count)
    limits = [max([1e-8] + [v[idx][np.isfinite(v[idx])].max()
                             for v in panels.values() if np.isfinite(v[idx]).any()])
              for idx in (0, 1)]
    for suite, (median, sd, count) in panels.items():
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 6), constrained_layout=True)
        fig.suptitle(f"{suite}   ·   {len(meta['tasks'])} tasks   ·   {meta['episodes']} episodes per task")
        for ax, data, title, palette, limit in zip(
                axes, (median, sd), ("Median across tasks", "Standard deviation across tasks"),
                ("YlGnBu", "Oranges"), limits):
            colors = plt.get_cmap(palette).copy()
            colors.set_bad("#ededed")
            image = ax.imshow(data, cmap=colors, vmin=0, vmax=limit)
            ax.xaxis.tick_top()
            ax.xaxis.set_label_position("top")
            ax.set(xticks=range(6), yticks=range(6), xlabel="Chunk gap Δc",
                   ylabel="Denoising step gap Δk", title=title)
            for k, c in np.ndindex(6, 6):
                value = f"{data[k,c]:.2f}" if np.isfinite(data[k,c]) else "—"
                ax.text(c, k, f"{value}\nn={count[k,c]}", ha="center", va="center",
                        fontsize=8, color="white" if data[k,c] > .65*limit else "black")
            fig.colorbar(image, ax=ax, orientation="horizontal", label="Relative L2 error")
        fig.savefig(output / f"{suite}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=2)
    args = parser.parse_args()
    if args.command == "run":
        if args.episodes < 1:
            parser.error("--episodes must be positive")
        args.out.mkdir(parents=True, exist_ok=True)
        args.spec = args.out / "trace-profile.json"
        cfg = Path(__file__).with_name("settings.json")
        args.spec.write_text(json.dumps({"trace": {"mode": "trace", "config": json.loads(cfg.read_text())}}))
        args.suites, args.tasks = sweep.SUITES, list(range(10))
        args.policies, args.horizon = ["trace"], 16
        os.environ["RR_GAP_GRID"] = "1"
        sweep.run(args)
    plot(args.out)
