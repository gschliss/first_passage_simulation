"""Time evolution of the signalling gradient under receptor depletion (L133, L134).

    python scripts/plot_gradient_time.py results/gradient/<run> --out docs/figures/gradient_time

Six panels, reading one run's profile.csv and batches.csv:

  the gradient     the morphogen picture: cumulative molecules captured **per cell** against
                   distance from the source, one curve per time snapshot, light (early) to
                   dark (late). This is integrated signal received, not concentration.
  live shape       the *instantaneous* profile, each snapshot divided by its own ring-1 value,
                   log y. A gradient of fixed shape would give one family of parallel curves.
  decay length     lambda per snapshot, from a Poisson-weighted exponential fit over the
                   interior rings, with its standard error. The headline number.
  depletion front  fraction of each ring's receptors still available.
  time course      cumulative capture per cell against time, one line per ring.
  fate             capture and escape fractions, which drift as the inner rings saturate.

Rings past --target-ring sit in the outer buffer of the cluster, where a molecule can leave
the tissue instead of being captured; they are drawn dashed as a reminder, and the fit uses
only the interior rings.

Distance is ring x the centre-to-centre spacing. Time is dose / flux, so it only exists if the
run was given --flux; without one the x axis is cumulative dose instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import vizstyle

SPACING = 20.5  # µm, centre to centre (L2)


def decay_length(rings, per_cell, counts):
    """lambda and its standard error from a Poisson-weighted fit of log(per cell) vs ring.

    Weighting by the molecule count is what keeps a ring that caught 18 molecules from
    dominating one that caught 160; the residual scale is folded into the error, so a profile
    that is not exponential reports an honestly wide lambda rather than a confident wrong one.
    """
    ok = (counts > 0) & (per_cell > 0)
    if ok.sum() < 3:
        return np.nan, np.nan
    x, y, w = rings[ok].astype(float), np.log(per_cell[ok]), counts[ok]
    A = np.vstack([x, np.ones_like(x)]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    beta = cov @ (A.T @ W @ y)
    res = y - A @ beta
    chi2 = (w * res ** 2).sum() / max(len(x) - 2, 1)
    slope = -beta[0]
    if slope <= 0:
        return np.nan, np.nan
    se = np.sqrt(cov[0, 0] * chi2)
    return SPACING / slope, SPACING * se / slope ** 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="docs/figures/gradient_time")
    ap.add_argument("--snapshots", type=int, default=7, help="how many time curves to draw")
    ap.add_argument("--max-ring", type=int, default=6)
    args = ap.parse_args()
    vizstyle.use()

    run = Path(args.run)
    prof = pd.read_csv(run / "profile.csv")
    prof = prof[(prof.layout == prof.layout.min()) & (prof.ring <= args.max_ring)]
    bat = pd.read_csv(run / "batches.csv")
    bat = bat[bat.layout == bat.layout.min()].sort_values("batch")
    a = json.loads((run / "args.json").read_text()) if (run / "args.json").exists() else {}
    has_time = prof.t_s.notna().all()
    target = a.get("target_ring", args.max_ring)
    n_mol = a.get("n", 1)

    batches = sorted(prof.batch.unique())
    picks = [batches[i] for i in np.unique(
        np.linspace(0, len(batches) - 1, min(args.snapshots, len(batches))).astype(int))]
    shades = vizstyle.SEQ(np.linspace(0.22, 1.0, len(picks)))

    rings = np.array(sorted(prof.ring.unique()))
    x = rings * SPACING
    inside = rings[rings <= target]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.0))
    ax_g, ax_s, ax_l = axes[0]
    ax_a, ax_t, ax_f = axes[1]

    def draw(ax, y, colour, label=None):
        """Dashed through the buffer rings, solid with markers through the interior."""
        ax.plot(x, y, "--", color=colour, lw=1.4, zorder=2)
        ax.plot(x[:len(inside)], y[:len(inside)], "o-", color=colour, label=label, zorder=3)

    for b, colour in zip(picks, shades):
        snap = prof[prof.batch == b].set_index("ring")
        when = vizstyle.fmt_time(snap.t_s.iloc[0]) if has_time else f"{snap.dose.iloc[0]:,.0f}"
        draw(ax_g, snap.per_cell_cumulative.reindex(rings).to_numpy(), colour, when)
        inst = snap.per_cell_this_batch.reindex(rings).to_numpy()
        draw(ax_s, inst / inst[0], colour)
        draw(ax_a, 100 * snap.available.reindex(rings).to_numpy(), colour)

    ax_g.set_ylabel("molecules captured per cell (cumulative)")
    ax_g.set_title("The signalling gradient over time", loc="left")
    ax_g.legend(frameon=False, fontsize=8.5, title="time" if has_time else "dose (molecules)",
                title_fontsize=8.5, loc="upper right", ncol=2)

    ax_s.set_yscale("log")
    ax_s.axhline(1.0, color=vizstyle.MUTED, lw=0.9, ls=":", zorder=1)
    ax_s.set_ylabel("captures per cell now, relative to ring 1")
    ax_s.set_title("Shape of the live profile: it flattens", loc="left")

    ax_a.set_ylim(0, 102)
    ax_a.set_ylabel("receptors still available (%)")
    ax_a.set_title("The depletion front", loc="left")

    for ax in (ax_g, ax_s, ax_a):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}\n{r * SPACING:.0f}" for r in rings])
        ax.set_xlabel("ring / distance from the source cell (µm)")
        vizstyle.style(ax)

    # Decay length of the live profile, against how far the inner ring has been consumed.
    fit = []
    for b in batches:
        snap = prof[prof.batch == b].set_index("ring")
        ins = snap.reindex(inside)
        lam, se = decay_length(inside, ins.per_cell_this_batch.to_numpy(),
                               ins.captured_this_batch.to_numpy() * n_mol)
        fit.append((snap.t_s.iloc[0] if has_time else snap.dose.iloc[0],
                    100 * snap.available.loc[1], lam, se))
    fit = np.array(fit)
    ax_l.errorbar(fit[:, 1], fit[:, 2], yerr=fit[:, 3], fmt="o-", color=vizstyle.SWITCH,
                  ecolor=vizstyle.GRID, elinewidth=2, capsize=0, markersize=6)
    ax_l.invert_xaxis()
    ax_l.set_xlabel("ring-1 receptors still available (%)  -->  time")
    ax_l.set_ylabel("decay length λ (µm)")
    ax_l.set_title(f"The gradient gets shallower (fit over rings 1-{target})", loc="left")
    ax_l.annotate(f"{fit[0, 2]:.0f} µm", (fit[0, 1], fit[0, 2]), textcoords="offset points",
                  xytext=(8, -14), fontsize=9, color=vizstyle.SECONDARY)
    ax_l.annotate(f"{fit[-1, 2]:.0f} µm", (fit[-1, 1], fit[-1, 2]), textcoords="offset points",
                  xytext=(-6, 10), fontsize=9, color=vizstyle.SECONDARY, ha="right")
    vizstyle.style(ax_l)

    for r, colour in zip(rings, vizstyle.SEQ(np.linspace(0.95, 0.25, len(rings)))):
        line = prof[prof.ring == r].sort_values("batch")
        ax_t.plot(line.t_s if has_time else line.dose, line.per_cell_cumulative,
                  "-" if r <= target else "--", color=colour, lw=2 if r <= target else 1.4,
                  label=f"ring {r}")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_ylabel("molecules captured per cell (cumulative)")
    ax_t.set_title("Time course, by ring", loc="left")
    ax_t.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)

    ax_f.plot(bat.t_s if has_time else bat.dose, 100 * bat.captured, "-",
              color=vizstyle.SWITCH, label="captured")
    ax_f.plot(bat.t_s if has_time else bat.dose, 100 * bat.escaped, "-",
              color=vizstyle.REFERENCE, label="escaped the cluster")
    ax_f.set_ylim(0, 102)
    ax_f.set_ylabel("share of released molecules (%)")
    ax_f.set_title("Fate of a released molecule", loc="left")
    ax_f.legend(frameon=False, fontsize=8.5, loc="center left")

    for ax in (ax_t, ax_f):
        ax.set_xlabel("time (s)" if has_time else "cumulative dose (molecules)")
        vizstyle.style(ax)

    bits = []
    if a:
        bits = [f"{a['receptors_per_cell']} receptors/cell",
                f"{100 / a['finds']:g}% capture efficiency",
                f"{100 * a['free_fraction']:g}% free", f"{a['dwell']:g} s dwell",
                f"{a['n']} molecules/batch"]
        if a.get("flux"):
            bits.append(f"source flux {a['flux']:g} molecules/s")
    fig.suptitle("Gradient formation under permanent receptor depletion (L134)"
                 + ("  --  " + ", ".join(bits) if bits else "")
                 + f"\nsolid = interior (rings 1-{target}); dashed = outer buffer, where a molecule can leave the cluster",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vizstyle.save(fig, args.out)
    print(f"wrote {args.out}.png / .pdf")
    print(f"lambda {fit[0, 2]:.1f} +- {fit[0, 3]:.1f} -> {fit[-1, 2]:.1f} +- {fit[-1, 3]:.1f} µm")


if __name__ == "__main__":
    main()
