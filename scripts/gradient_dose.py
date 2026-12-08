"""Gradient formation under receptor depletion: a dose series (L133).

    python scripts/gradient_dose.py --out results/gradient/pilot --batches 20

One *batch* is an ordinary, fully parallel run of ``--n`` walkers against a frozen receptor
field; between batches the receptors that captured are depleted (``fpsim.depletion``). Batch
*m* is therefore the tissue after a cumulative dose of Phi_m molecules released from the
source cell, and for a constant source flux J the time axis is simply t = Phi / J -- with
permanent depletion the state depends only on cumulative dose, not on the rate it arrived at.

The dose step is chosen *after* each batch runs, since the simulation does not depend on it:
by default the increment is whatever keeps the most heavily loaded cell from losing more than
``--max-deplete`` of its receptors in one batch, which is the quasi-static condition the
two-timescale scheme rests on.

Each ``--layouts`` layout is an independent tissue: its own receptor positions and its own
persistent depletion state, run as its own dose chain. Receptor identity only has meaning
alongside a fixed layout, so a chain never re-draws one.

Outputs, under ``--out``:
    layout<L>/state.npz             current availability, (n_sites, n_per_cell) bool
    layout<L>/batch<NNN>/           one run directory per batch (chunks + config.json)
    batches.csv                     one row per (layout, batch): dose, outcomes, timings
    profile.csv                     one row per (layout, batch, ring): the gradient
    cells.csv                       per-cell cumulative captures, for within-ring spread
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fpsim import depletion
from fpsim.config import Sweep, load_config
from fpsim.jobs import Task, merge, run_task
from fpsim.lattice import make_cluster


def build_config(args) -> "object":
    cfg = load_config(args.config)
    g = dataclasses.replace(cfg.geometry, target_ring=args.target_ring,
                            rings_beyond_target=args.rings_beyond)
    r = dataclasses.replace(cfg.receptors, n_per_cell=args.receptors_per_cell,
                            capture_radius=args.capture_radius / 1000.0,
                            finds_to_capture=args.finds, on_cells=args.receptors_on)
    run = dataclasses.replace(cfg.run, n_molecules=args.n, t_max=args.t_max, seed=args.seed)
    sweep = (Sweep("gradient", free_fraction=1.0) if args.free_only
             else Sweep("gradient", free_fraction=args.free_fraction, bound_dwell=args.dwell))
    d = cfg.diffusion if args.d_free is None else dataclasses.replace(cfg.diffusion, d_free=args.d_free)
    return dataclasses.replace(cfg, geometry=g, receptors=r, run=run, diffusion=d, sweeps=(sweep,))


def run_batch(cfg, out_dir: Path, args, layout_seed: int, availability) -> pd.DataFrame:
    """Simulate one batch into ``out_dir`` and return its per-molecule table."""
    per_chunk = args.n // args.chunks
    for chunk in range(args.chunks):
        run_task(cfg, Task(sweep_index=0, chunk=chunk), per_chunk, out_dir,
                 layout_seed=layout_seed, availability=availability)
    molecules, _, problems = merge(out_dir, expected_chunks=args.chunks)
    for p in problems:
        if "several code versions" not in p:
            raise RuntimeError(f"{out_dir}: {p}")
    return molecules


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/lattice3d.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="walkers per batch")
    ap.add_argument("--chunks", type=int, default=1, help="split each batch into this many chunks")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--layouts", type=int, default=1, help="independent tissues, each its own dose chain")
    ap.add_argument("--receptors-per-cell", type=int, default=500)
    ap.add_argument("--receptors-on", default="all", choices=("all", "target"))
    ap.add_argument("--finds", type=int, default=100, help="finds to capture; 100 = 1%% capture efficiency")
    ap.add_argument("--capture-radius", type=float, default=2.0, help="nm")
    ap.add_argument("--target-ring", type=int, default=4)
    ap.add_argument("--rings-beyond", type=int, default=2)
    ap.add_argument("--free-fraction", type=float, default=0.05)
    ap.add_argument("--dwell", type=float, default=1.0, help="bound dwell, s")
    ap.add_argument("--free-only", action="store_true", help="the non-switching reference walker")
    ap.add_argument("--d-free", type=float, default=None)
    ap.add_argument("--t-max", type=float, default=100000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-deplete", type=float, default=0.05,
                    help="cap on the fraction of any one cell's receptors consumed per batch")
    ap.add_argument("--dose-per-batch", type=float, default=None,
                    help="fixed dose increment (molecules released); overrides --max-deplete")
    ap.add_argument("--until-dose", type=float, default=None, help="stop once this cumulative dose is reached")
    ap.add_argument("--recycle-rate", type=float, default=0.0, help="receptor recovery rate, 1/s (0 = permanent)")
    ap.add_argument("--flux", type=float, default=None,
                    help="source flux, molecules/s; sets the time axis and is required with --recycle-rate")
    args = ap.parse_args()

    if args.recycle_rate > 0 and not args.flux:
        ap.error("--recycle-rate needs --flux, to turn a dose increment into a time interval")
    if args.n % args.chunks:
        ap.error("--n must be a multiple of --chunks")

    cfg = build_config(args)
    cluster = make_cluster(cfg.geometry)
    n_per_cell = cfg.receptors.n_per_cell
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    # The cells that carry receptors, exactly as fpsim.receptors.make_receptors picks them.
    with_receptors = (np.flatnonzero((cluster.ring >= 1) & (cluster.ring <= cluster.rings))
                      if cfg.receptors.on_cells == "all"
                      else cluster.cells_in_ring(cfg.geometry.target_ring))

    batch_rows, profile_rows = [], []
    cell_totals = {}
    for layout in range(args.layouts):
        ldir = out / f"layout{layout:02d}"
        ldir.mkdir(exist_ok=True)
        state_path = ldir / "state.npz"
        available = (depletion.load_state(state_path) if state_path.exists()
                     else depletion.new_state(cluster.n_sites, n_per_cell))
        rng = np.random.default_rng([args.seed, 777, layout])
        dose = 0.0
        cum = np.zeros(cluster.n_sites)

        for batch in range(args.batches):
            chash = depletion.state_hash(available)
            bcfg = dataclasses.replace(
                cfg, receptors=dataclasses.replace(cfg.receptors, availability_hash=chash))
            bdir = ldir / f"batch{batch:03d}"
            t0 = time.time()
            molecules = run_batch(bcfg, bdir, args, layout_seed=layout, availability=available)
            wall = time.time() - t0

            cap = molecules[molecules.outcome == "captured"]

            # Choose this batch's dose increment from its own capture distribution (quasi-static).
            share = np.bincount(cap.final_cell.to_numpy(), minlength=cluster.n_sites) / len(molecules)
            top = share.max() if len(cap) else 0.0
            if args.dose_per_batch is not None:
                step = float(args.dose_per_batch)
            elif top > 0:
                step = args.max_deplete * n_per_cell / top
            else:
                step = float(args.n)  # nothing captured: the field cannot move, so any step is safe
            weight = step / len(molecules)
            consumed = depletion.consume(available, cap.final_cell.to_numpy(),
                                         cap.receptor_id.to_numpy(), weight, rng)
            dose += step
            dt = step / args.flux if args.flux else np.nan
            back = depletion.recycle(available, args.recycle_rate, dt, with_receptors, rng)
            depletion.save_state(state_path, available)
            cum += share * step

            avail_ring = depletion.by_ring(available, with_receptors, cluster.ring)
            batch_rows.append(dict(
                layout=layout, batch=batch, dose=dose, dose_step=step, weight=weight,
                t_s=dose / args.flux if args.flux else np.nan,
                n=len(molecules), captured=len(cap) / len(molecules),
                escaped=(molecules.outcome == "escaped").mean(),
                timeout=(molecules.outcome == "timeout").mean(),
                capture_t_median=cap.t_end.median() if len(cap) else np.nan,
                receptors_consumed=sum(consumed.values()), receptors_recycled=back,
                available=float(available[with_receptors].mean()),
                availability_hash=chash, wall_s=wall))
            for r, frac in avail_ring.items():
                in_ring = with_receptors[cluster.ring[with_receptors] == r]
                profile_rows.append(dict(
                    layout=layout, batch=batch, dose=dose,
                    t_s=dose / args.flux if args.flux else np.nan, ring=r, n_cells=len(in_ring),
                    captured_this_batch=float(share[in_ring].sum()),
                    # Per cell is the gradient: ring k holds more cells than ring k-1 (12, 44, 96,
                    # 170, ...), so a flat per-ring share is already a steep per-cell decay.
                    per_cell_this_batch=float(share[in_ring].mean()),
                    captured_cumulative=float(cum[in_ring].sum()),
                    per_cell_cumulative=float(cum[in_ring].mean()),
                    available=frac))
            print(f"layout {layout} batch {batch:3d}  dose {dose:11.0f}  captured "
                  f"{len(cap) / len(molecules):6.1%}  escaped {(molecules.outcome == 'escaped').mean():6.1%}  "
                  f"available {float(available[with_receptors].mean()):6.1%}  {wall:6.1f} s", flush=True)

            pd.DataFrame(batch_rows).to_csv(out / "batches.csv", index=False)
            pd.DataFrame(profile_rows).to_csv(out / "profile.csv", index=False)
            if args.until_dose and dose >= args.until_dose:
                break

        cell_totals[layout] = cum.copy()

    rows = [dict(layout=l, cell=int(c), ring=int(cluster.ring[c]), captured_cumulative=float(v[c]))
            for l, v in cell_totals.items() for c in with_receptors]
    pd.DataFrame(rows).to_csv(out / "cells.csv", index=False)
    print(f"\nwrote {out}/batches.csv, profile.csv, cells.csv")


if __name__ == "__main__":
    main()
