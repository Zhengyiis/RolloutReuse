"""Plot median two-stream residual reuse error from a gap-grid trace."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cells = [[[] for _ in range(6)] for _ in range(6)]
    with args.trace.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "gap_pair":
                error = max(row["video_error"], row["action_error"])
                cells[row["dk"]][row["dc"]].append(error)
    if not cells[0][0]:
        parser.error("Trace has no gap_pair records. Enable RR_GAP_GRID=1 during trace.")
    grid = np.array([[np.median(v) if v else np.nan for v in line] for line in cells])
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    colors = plt.get_cmap("RdYlGn_r").copy()
    colors.set_bad("#eeeeee")
    img = ax.imshow(grid, cmap=colors, vmin=0, vmax=max(np.nanmax(grid), 1e-8))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set(xticks=range(6), yticks=range(6), xlabel="Chunk gap Δc", ylabel="Denoising step gap Δk")
    for k, line in enumerate(cells):
        for c, values in enumerate(line):
            label = f"{grid[k,c]:.2f}\nn={len(values)}" if values else "—"
            ax.text(c, k, label, ha="center", va="center",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.72, pad=2))
    fig.colorbar(img, ax=ax, orientation="horizontal",
                 label="Median of max(video, action) relative L2 error")
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
