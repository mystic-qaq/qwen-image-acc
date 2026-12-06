"""Heatmaps and dynamics comparison from block-delta drift profiles.

Reads results/t_axis/drift/drift_<preset>.csv (from t_drift_analysis.py) and writes
results/t_axis/drift/drift_heatmap.png and drift_dynamics.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_table(root, preset):
    rows = list(csv.DictReader((root / f"drift_{preset}.csv").open(encoding="utf-8")))
    steps = sorted({int(r["step"]) for r in rows})
    blocks = sorted({int(r["block"]) for r in rows})
    rel = np.full((len(steps), len(blocks)), np.nan)
    cos = np.full_like(rel, np.nan)
    for row in rows:
        i, j = steps.index(int(row["step"])), blocks.index(int(row["block"]))
        rel[i, j] = float(row["mean_rel_l1"])
        cos[i, j] = float(row["mean_cosine"])
    return steps, blocks, rel, cos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "t_axis" / "drift")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, preset in zip(axes, ("lightning", "base")):
        steps, blocks, rel, _ = load_table(args.root, preset)
        image = ax.imshow(rel, aspect="auto", cmap="magma", vmin=0, vmax=1.3,
                          extent=[-0.5, 31.5, steps[-1] + 0.5, steps[0] - 0.5])
        ax.set_xlabel("block index")
        ax.set_ylabel("step index (0 = first)")
        ax.set_title(f"{preset}: adjacent-step relative L1 drift of block deltas")
        ax.set_yticks(steps[::4] if preset == "base" else steps)
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(args.root / "drift_heatmap.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for preset, color in (("lightning", "tab:red"), ("base", "tab:blue")):
        steps, blocks, rel, _ = load_table(args.root, preset)
        mean = np.nanmean(rel, axis=1)
        ax.plot(steps, mean, marker="o", ms=3, color=color,
                label=f"{preset} ({len(steps)} steps)")
    ax.set_xlabel("step index")
    ax.set_ylabel("mean relative L1 drift across 32 blocks")
    ax.set_title("4-step Lightning vs 40-step Base: temporal redundancy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.root / "drift_dynamics.png", dpi=150)
    print("wrote drift_heatmap.png, drift_dynamics.png")


if __name__ == "__main__":
    main()