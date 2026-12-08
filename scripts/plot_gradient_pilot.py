"""Per-cell capture gradient across the L133 pilot conditions.

    python scripts/plot_gradient_pilot.py results/gradient/* --out docs/figures/gradient_pilot

Reads each run's profile.csv (undepleted batch 0) and draws, per target ring, the share of
released molecules captured **per cell**. Per cell is the gradient that matters: ring k holds
more cells than ring k-1 (12, 44, 96, 170), so a flat per-ring share is already a steep
per-cell decay. The right panel gives the share per ring, for comparison, and the capture and
escape fractions are in the legend, since a profile that looks shallow because most molecules
escaped is not a gradient.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizstyle

RINGS = [1, 2, 3, 4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="docs/figures/gradient_pilot")
    args = ap.parse_args()
    vizstyle.use()

    runs = []
    for d in args.runs:
        d = Path(d)
        if not (d / "profile.csv").exists():
            continue
        prof = pd.read_csv(d / "profile.csv")
        prof = prof[prof.batch == prof.batch.min()]
        if "per_cell_this_batch" not in prof:  # profiles written before that column existed
            prof = prof.assign(per_cell_this_batch=prof.captured_this_batch / prof.n_cells)
        batches = pd.read_csv(d / "batches.csv")
        b = batches[batches.batch == batches.batch.min()].iloc[0]
        a = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
        name = (f"{a['receptors_per_cell']} receptors, {100 / a['finds']:g}% efficiency, "
                f"{100 * a['free_fraction']:g}% free, {a['dwell']:g} s dwell"
                if a.get("finds") else d.name)
        runs.append((name, prof.set_index("ring"), b))
    if not runs:
        raise SystemExit("no runs with a profile.csv")
    runs.sort(key=lambda r: -r[1].per_cell_this_batch.get(4, 0))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    shades = vizstyle.SEQ(np.linspace(0.35, 0.95, len(runs)))
    for (name, prof, b), colour in zip(runs, shades):
        label = f"{name}  ({b.captured:.0%} captured, {b.escaped:.0%} escaped)"
        for ax, col in zip(axes, ("per_cell_this_batch", "captured_this_batch")):
            y = [prof[col].get(k, np.nan) for k in RINGS]
            y = [v if v and v > 0 else np.nan for v in y]
            ax.plot(RINGS, y, "o-", color=colour, label=label if col == "per_cell_this_batch" else None)

    for ax, title, ylab in zip(
            axes,
            ("Per cell: the gradient", "Per ring: all the cells at that distance"),
            ("share of released molecules captured, per cell", "share captured on the ring")):
        ax.set_yscale("log")
        ax.set_xticks(RINGS)
        ax.set_xlabel("target ring (distance from the source cell)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        vizstyle.style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Receptor-depletion pilot (L133): where a released molecule is captured, "
                 "undepleted receptor field", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    vizstyle.save(fig, args.out)
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
