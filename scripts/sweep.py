"""Enumerate a parameter matrix as independent cells and run one of them (L97).

One cell is one `dimension_experiment.py` invocation: a switching walker and its free-only
reference over the same shared receptor layouts. Cells do not talk to each other, so a whole
matrix is a SLURM array over cell indices. See `docs/cluster.md`.

    python scripts/sweep.py --plan matrix_d05 --list
    python scripts/sweep.py --plan matrix_d05 --stage base --print-n-tasks
    python scripts/sweep.py --plan matrix_d05 --stage base --array-task 0

A plan is a list of blocks; each block is a cross product of axis values. Cells that come out
identical (blocks overlap by design -- the density and distance grids share a corner) are
deduplicated, first occurrence winning. To enlarge a sweep, add axis values or a block below.

Reference reuse and the two stages
----------------------------------
The free-only reference never binds, so its trajectories do not depend on the free fraction or
the bound dwell (L95, verified bit-identical). It also costs ~97% of the compute (L95). Cells
therefore fall into reuse groups: everything that shares a reference. Within a group, one
"base" cell computes the reference and the rest copy it.

    --stage base   the group representatives; no dependencies, run these first
    --stage rest   the others, each with --reuse-reference pointing at its base cell
    --stage all    every cell, each computing its own reference (no dependency, ~5x the
                   core-hours, one array instead of two -- usually the better trade)

Only `--stage rest` requires that `--stage base` has finished.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIVER = PROJECT_ROOT / "scripts" / "dimension_experiment.py"

# Axis values that appear in several blocks.
FREES = [0.001, 0.01, 0.05, 0.2, 0.5]
BASE_FREE = 0.05  # the free fraction whose cell computes the reference for its group

# Flags that do NOT change the free-only reference, so cells differing only in these share one.
# The reference never binds, so neither the free fraction nor the dwell *value* reaches it. The
# dwell *count* does, because molecule seeds depend on the sweep index, so group_key keeps it.
# t_max is deliberately absent: a different ceiling is a different reference run.
# out_root only says which experiment folder a cell is filed under (L121).
NOT_IN_REFERENCE = ("free_fraction", "dwells", "out_root")

# Paper experiments (paper_instructions/2026_11_02.txt, L121): 10 log-spaced steps per sweep,
# target rings 1-4, 1000 molecules per arm, t_max 5x the report's (100 000 s; 500 000 s for
# dwells >= 100 s). Raw output under PAPER_ROOT/<NN_experiment>/, figures in paper_figures/.
PAPER_ROOT = "results/paper_2026_11_02"
PAPER_FREES = [0.001, 0.00215, 0.00464, 0.01, 0.0215, 0.0464, 0.1, 0.215, 0.464, 1.0]
PAPER_DWELLS = ["0.01", "0.0359", "0.129", "0.464", "1.67", "5.99", "21.5", "77.4", "278", "1000"]
PAPER_DENSITY = [10, 28, 77, 215, 599, 1668, 4642, 12915, 35938, 100000]
PAPER_FINDS = [1000, 464, 215, 100, 46, 22, 10, 5, 2, 1]  # capture efficiency p = 1/N, 0.1% .. 100%
PAPER_RINGS = [1, 2, 3, 4]
PAPER_LONG = ["278", "1000"]  # dwells >= 100 s get the higher ceiling


def paper_deff_cell(dwell):
    """D_eff lags scaled to the dwell (L121): long lag max(2500 s, 10 x dwell), short lag a tenth
    of that, and a run three long lags long."""
    long_lag = max(2500.0, 10 * float(dwell))
    return dict(dwells=[dwell], long_lag=[long_lag], short_lag=[long_lag / 10], cal_t_max=[3 * long_lag])


# Revised paper experiments (paper_instructions/2026_11_18.txt, L125): 5000 receptors by default,
# human-chosen steps, extra points where the behaviour changes, near-zero stand-ins for 0% free
# (0.01%) and 0 ms dwell (0.1 ms), FGF vs HH at 75 / 5 / 1% free.
PAPER2_ROOT = "results/paper_2026_11_18"
PAPER2_FREES = [0.0001, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.015, 0.02,
                0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PAPER2_DWELLS = ["0.0001", "0.001", "0.01", "0.05", "0.1", "0.5", "1", "5", "10", "25", "40", "50", "60", "75",
                 "100", "250", "500", "1000"]
PAPER2_LONG = ["100", "250", "500", "1000"]  # dwells >= 100 s: t_max 500 000 s
PAPER2_DENSITY = [1, 10, 50, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 4000, 5000, 7500,
                  10000, 25000, 50000, 100000]
PAPER2_FINDS = [1000, 500, 200, 100, 50, 20, 10, 5, 4, 2, 1]  # efficiency 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100%


def paper2_deff_cell(dwell):
    """L125: instantaneous D from a 2 s lag (the stored-trajectory interval), effective D from a very
    long lag max(5000 s, 20 x dwell); runs three long lags, in a 20-ring cluster."""
    long_lag = max(5000.0, 20 * float(dwell))
    return dict(dwells=[dwell], long_lag=[long_lag], short_lag=[2.0], cal_t_max=[3 * long_lag])


PAPER2_GAPS_NM = [1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 100, 200, 500, 1000, 2000]  # experiment 6 (L127)
PAPER2_HALF_STEP = 0.03125  # half of configs/lattice3d.yaml's distance_fraction 0.0625 (L94)


PLANS_PAPER_DEFF_COMMON = dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, tag="paper", n=1000,
                               layouts=20, target_ring=2, receptors_per_cell=1000, free_fraction=BASE_FREE,
                               calibration_only=True, calibrate_switch_only=True)
PAPER_DEFF_BLOCKS = ([dict(free_fraction=PAPER_FREES, out_root=[f"{PAPER_ROOT}/01_confinement/deff"],
                           **paper_deff_cell("1"))]
                     + [dict(out_root=[f"{PAPER_ROOT}/02_dwell_time/deff"], **paper_deff_cell(d)) for d in PAPER_DWELLS])

PLANS = {
    # The matrix behind docs/report_d05.md (L96). 87 cells.
    "matrix_d05": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="d05", n=400, layouts=20, dwells="1"),
        blocks=[
            dict(free_fraction=FREES, finds=[1, 5], target_ring=[1, 2, 3, 4],
                 receptors_per_cell=[1000]),
            dict(free_fraction=FREES, finds=[1, 5], target_ring=[2],
                 receptors_per_cell=[100, 300, 1000, 3000, 10000]),
            # Dwell line. 100 s and 600 s need a higher ceiling, which changes the run (and the
            # reference), so they form their own groups rather than reusing the 20 000 s one.
            dict(free_fraction=[BASE_FREE], finds=[1], target_ring=[2], receptors_per_cell=[1000],
                 dwells=["0.01", "0.1", "1", "10"]),
            dict(free_fraction=[BASE_FREE], finds=[1], target_ring=[2], receptors_per_cell=[1000],
                 dwells=["100", "600"], t_max=100000),
            # Dwell cline at 5 finds. No t_max variants: L109 found nothing times out at the
            # default, so the 100 s and 600 s points need no raised ceiling (the N = 1 line
            # above uses one, which turned out to be unnecessary but is kept so its runs stay
            # addressable by their existing config hashes).
            dict(free_fraction=[BASE_FREE], finds=[5], target_ring=[2], receptors_per_cell=[1000],
                 dwells=["0.01", "0.1", "1", "10", "100", "600"]),
            dict(free_fraction=[BASE_FREE], finds=[1, 2, 5, 10], target_ring=[2],
                 receptors_per_cell=[1000]),
        ],
    ),
    # The ring-2 blocks of matrix_d05 (density grid, dwell line, efficiency line) moved to ring 3,
    # with every t_max doubled (L114). 57 cells in 13 reuse groups.
    "ring3_t2x": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="d05", n=400, layouts=20, dwells="1", t_max=40000),
        blocks=[
            dict(free_fraction=FREES, finds=[1, 5], target_ring=[3],
                 receptors_per_cell=[100, 300, 1000, 3000, 10000]),
            dict(free_fraction=[BASE_FREE], finds=[1], target_ring=[3], receptors_per_cell=[1000],
                 dwells=["0.01", "0.1", "1", "10"]),
            dict(free_fraction=[BASE_FREE], finds=[1], target_ring=[3], receptors_per_cell=[1000],
                 dwells=["100", "600"], t_max=200000),
            dict(free_fraction=[BASE_FREE], finds=[1, 2, 5, 10], target_ring=[3],
                 receptors_per_cell=[1000]),
        ],
    ),
    # The ring3_t2x dwell line at N = 5 (L115). The 100/600 s block comes first so its new
    # reference is base task 0; the 1 s N = 5 cell is ring3_t2x's own base cell (already run).
    # Receptors on every cell but the source, 5 finds, arrivals read at rings 1-3 of a ring-3-sized
    # cluster (L117-L118). The switching walker almost never passes ring 1 (pilot: 0 of 1200 reached
    # ring 3) while the free-only one is ~200x costlier per molecule, so the two arms are sampled
    # separately: allrec_n5 runs only switching chunks (--arm switch) at 1 000 000 molecules over 200
    # layouts; allrec_n5_ref is two complete small cells that supply the reference, one per t_max.
    "allrec_n5": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="d05", n=1000000, layouts=200, dwells="1", t_max=40000, finds=5,
                    target_ring=3, receptors_per_cell=1000, receptors_on="all"),
        blocks=[
            dict(free_fraction=FREES),
            dict(free_fraction=[BASE_FREE], dwells=["0.01", "0.1", "1", "10"]),
            dict(free_fraction=[BASE_FREE], dwells=["100", "600"], t_max=200000),
        ],
    ),
    "allrec_n5_ref": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="d05", n=4000, layouts=20, dwells="1", t_max=40000, finds=5,
                    target_ring=3, receptors_per_cell=1000, receptors_on="all",
                    free_fraction=BASE_FREE),
        blocks=[dict(dwells=["1"]), dict(dwells=["100"], t_max=200000)],
    ),
    "paper": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="paper", n=1000, layouts=20, dwells="1", t_max=100000, finds=1,
                    receptors_per_cell=1000, free_fraction=BASE_FREE),
        blocks=[
            dict(free_fraction=PAPER_FREES, target_ring=PAPER_RINGS, out_root=f"{PAPER_ROOT}/01_confinement"),
            dict(dwells=[d for d in PAPER_DWELLS if d not in PAPER_LONG], target_ring=PAPER_RINGS,
                 out_root=f"{PAPER_ROOT}/02_dwell_time"),
            dict(dwells=PAPER_LONG, t_max=500000, target_ring=PAPER_RINGS, out_root=f"{PAPER_ROOT}/02_dwell_time"),
            dict(receptors_per_cell=PAPER_DENSITY, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER_ROOT}/03_receptor_density"),
            dict(finds=PAPER_FINDS, target_ring=PAPER_RINGS, out_root=f"{PAPER_ROOT}/04_capture_efficiency"),
            dict(free_fraction=[0.5], finds=PAPER_FINDS, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER_ROOT}/05_fgf_vs_hh"),
            # L122: the cells still searching at 100 000 s, again at 500 000 s. Appended last so no
            # earlier task index moves; they reuse 02_dwell_time's 500 000 s references.
            dict(free_fraction=[0.001], target_ring=[3, 4], t_max=500000,
                 out_root=f"{PAPER_ROOT}/01_confinement/tmax500000"),
            dict(free_fraction=[0.00215], target_ring=[4], t_max=500000,
                 out_root=f"{PAPER_ROOT}/01_confinement/tmax500000"),
            # L123: an intermediate 1%-free walker for the FGF vs HH comparison (user request);
            # appended last, reusing 04's references (the reference ignores the free fraction).
            dict(free_fraction=[0.01], finds=PAPER_FINDS, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER_ROOT}/05_fgf_vs_hh/1pct_free"),
        ],
    ),
    # Effective diffusion for experiments 1 and 2 (L121): receptor-free calibration only, in
    # deff_calibration's own 12-ring cluster, so the target ring does not enter (2 is nominal).
    "paper_deff": dict(common=PLANS_PAPER_DEFF_COMMON, blocks=PAPER_DEFF_BLOCKS),
    "paper2": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="paper", n=1000, layouts=20, dwells="1", t_max=100000, finds=1,
                    receptors_per_cell=5000, free_fraction=BASE_FREE),
        blocks=[
            dict(free_fraction=PAPER2_FREES, target_ring=PAPER_RINGS, out_root=f"{PAPER2_ROOT}/01_confinement"),
            dict(dwells=[d for d in PAPER2_DWELLS if d not in PAPER2_LONG], target_ring=PAPER_RINGS,
                 out_root=f"{PAPER2_ROOT}/02_dwell_time"),
            dict(dwells=PAPER2_LONG, t_max=500000, target_ring=PAPER_RINGS, out_root=f"{PAPER2_ROOT}/02_dwell_time"),
            dict(receptors_per_cell=PAPER2_DENSITY, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER2_ROOT}/03_receptor_density"),
            dict(finds=PAPER2_FINDS, target_ring=PAPER_RINGS, out_root=f"{PAPER2_ROOT}/04_capture_efficiency"),
            dict(free_fraction=[0.75], finds=PAPER2_FINDS, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER2_ROOT}/05_fgf_vs_hh/75pct_free"),
            dict(free_fraction=[0.01], finds=PAPER2_FINDS, target_ring=PAPER_RINGS,
                 out_root=f"{PAPER2_ROOT}/05_fgf_vs_hh/1pct_free"),
        ],
    ),
    "paper2_deff": dict(
        common=dict(PLANS_PAPER_DEFF_COMMON, receptors_per_cell=5000, cal_rings=20),
        blocks=[dict(free_fraction=PAPER2_FREES, out_root=[f"{PAPER2_ROOT}/01_confinement/deff"], **paper2_deff_cell("1"))]
               + [dict(out_root=[f"{PAPER2_ROOT}/02_dwell_time/deff"], **paper2_deff_cell(d)) for d in PAPER2_DWELLS],
    ),
    # L122: the same D_eff cells in a 20-ring cluster (up to 9.5% escaped the 12-ring one).
    "paper_deff20": dict(
        common=dict(PLANS_PAPER_DEFF_COMMON, cal_rings=20),
        blocks=[dict(b, out_root=[r.replace("/deff", "/deff_20rings") for r in b["out_root"]])
                for b in PAPER_DEFF_BLOCKS],
    ),
    # Experiment 6, tortuosity (L127): D of the pure-3D (free-only, receptor-free) walker vs the
    # cell-cell gap, with solid cells and with effectively invisible ones (1 nm radius at the same
    # spacing, gap' = 20 um + gap - 2 nm), plus a half-step check at the narrowest gap.
    "paper2_tortuosity": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, tag="paper", n=1000, layouts=20,
                    target_ring=2, receptors_per_cell=5000, free_fraction=1.0, dwells="1",
                    calibration_only=True, calibrate_switch_only=True, cal_rings=20,
                    long_lag=5000.0, short_lag=2.0, cal_t_max=15000.0),
        blocks=[dict(gap_nm=PAPER2_GAPS_NM, out_root=f"{PAPER2_ROOT}/06_tortuosity/solid")]
               + [dict(gap_nm=[20000 + g - 2], cell_radius=[0.001], out_root=[f"{PAPER2_ROOT}/06_tortuosity/invisible"])
                  for g in PAPER2_GAPS_NM]
               + [dict(gap_nm=[1], distance_fraction=[PAPER2_HALF_STEP], out_root=[f"{PAPER2_ROOT}/06_tortuosity/stepcheck"])]
               # L135: the switching walker (5% free, 1 s dwell) at every gap, solid cells only. Appended
               # last so the earlier task indices (0-30) are unchanged.
               + [dict(gap_nm=PAPER2_GAPS_NM, free_fraction=[BASE_FREE], out_root=[f"{PAPER2_ROOT}/06_tortuosity/switching"])],
    ),
    "ring3_t2x_n5dwell": dict(
        common=dict(config="configs/lattice3d.yaml", sizes="2", d_ref=0.5, skip_calibration=True,
                    tag="d05", n=400, layouts=20, dwells="1", t_max=40000),
        blocks=[
            dict(free_fraction=[BASE_FREE], finds=[5], target_ring=[3], receptors_per_cell=[1000],
                 dwells=["100", "600"], t_max=200000),
            dict(free_fraction=[BASE_FREE], finds=[5], target_ring=[3], receptors_per_cell=[1000],
                 dwells=["1", "0.01", "0.1", "10"]),
        ],
    ),
}


# L132: experiments 2-4 repeated below and above the switching-vs-free-only break-even (~5% free at
# ring 1, ~10% at ring 2): 1% and 50% free, target rings 1-2. The 5% cells come first, in paper2's
# order, so each group's base is the same 5% cell as in paper2 and the new cells reuse its free-only
# reference (the reference ignores the free fraction, L123). Submit only the new cells' rest tasks.
BREAKEVEN_FREES = [0.01, 0.5]
BREAKEVEN_RINGS = [1, 2]


def _breakeven_blocks(free, root):
    short = [d for d in PAPER2_DWELLS if d not in PAPER2_LONG]
    ff = [free]
    return [dict(free_fraction=ff, dwells=short, target_ring=BREAKEVEN_RINGS, out_root=f"{root}/02_dwell_time"),
            dict(free_fraction=ff, dwells=PAPER2_LONG, t_max=500000, target_ring=BREAKEVEN_RINGS,
                 out_root=f"{root}/02_dwell_time"),
            dict(free_fraction=ff, receptors_per_cell=PAPER2_DENSITY, target_ring=BREAKEVEN_RINGS,
                 out_root=f"{root}/03_receptor_density"),
            dict(free_fraction=ff, finds=PAPER2_FINDS, target_ring=BREAKEVEN_RINGS,
                 out_root=f"{root}/04_capture_efficiency")]


PLANS["paper2_breakeven"] = dict(
    common=PLANS["paper2"]["common"],
    blocks=[dict(free_fraction=[BASE_FREE], target_ring=BREAKEVEN_RINGS, out_root=f"{PAPER2_ROOT}/01_confinement")]
           + [dict(dwells=[d for d in PAPER2_DWELLS if d not in PAPER2_LONG], target_ring=BREAKEVEN_RINGS,
                   out_root=f"{PAPER2_ROOT}/02_dwell_time"),
              dict(dwells=PAPER2_LONG, t_max=500000, target_ring=BREAKEVEN_RINGS, out_root=f"{PAPER2_ROOT}/02_dwell_time"),
              dict(receptors_per_cell=PAPER2_DENSITY, target_ring=BREAKEVEN_RINGS,
                   out_root=f"{PAPER2_ROOT}/03_receptor_density"),
              dict(finds=PAPER2_FINDS, target_ring=BREAKEVEN_RINGS, out_root=f"{PAPER2_ROOT}/04_capture_efficiency")]
           + [b for f in BREAKEVEN_FREES
              for b in _breakeven_blocks(f, f"{PAPER2_ROOT}/07_breakeven/{100 * f:g}pct_free")],
)


def expand(plan):
    """Blocks -> an ordered, deduplicated list of cells (each a dict of driver flags)."""
    cells, seen = [], set()
    for block in plan["blocks"]:
        axes = {k: (v if isinstance(v, list) else [v]) for k, v in block.items()}
        for combo in itertools.product(*axes.values()):
            cell = dict(plan["common"], **dict(zip(axes, combo)))
            key = tuple(sorted((k, str(v)) for k, v in cell.items()))
            if key not in seen:
                seen.add(key)
                cells.append(cell)
    return cells


def group_key(cell):
    """Cells with the same key share a free-only reference."""
    n_dwells = len(str(cell.get("dwells", "")).split(","))
    return (tuple(sorted((k, str(v)) for k, v in cell.items() if k not in NOT_IN_REFERENCE)),
            n_dwells)


def split_stages(cells):
    """(base cells, [(cell, its base cell), ...]). The base of a group is its BASE_FREE cell if
    the group has one, else its first cell."""
    groups = {}
    for cell in cells:
        groups.setdefault(group_key(cell), []).append(cell)
    base_of, bases = {}, []
    for key, members in groups.items():
        base = next((c for c in members if c.get("free_fraction") == BASE_FREE), members[0])
        bases.append(base)
        base_of[key] = base
    rest = [(c, base_of[group_key(c)]) for c in cells if c not in bases]
    # Keep the plan's order so a task index is stable as long as the plan is.
    bases = [c for c in cells if c in bases]
    return bases, rest


def flags(cell):
    out = []
    for k, v in cell.items():
        name = "--" + k.replace("_", "-")
        if v is True:
            out.append(name)
        elif v is not False and v is not None:
            out += [name, str(v)]
    return out


def out_dir(cell):
    """Ask the driver where this cell lands; the naming rules live there, not here."""
    r = subprocess.run([sys.executable, str(DRIVER), *flags(cell), "--print-out-dir"],
                       capture_output=True, text=True, cwd=PROJECT_ROOT)
    if r.returncode != 0:
        raise SystemExit(f"could not resolve the run directory:\n{r.stderr}")
    return r.stdout.strip()


def label(cell):
    return " ".join(f"{k}={v}" for k, v in sorted(cell.items())
                    if k in ("free_fraction", "finds", "target_ring", "receptors_per_cell",
                             "dwells", "t_max"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="matrix_d05", choices=sorted(PLANS))
    p.add_argument("--stage", default="all", choices=("base", "rest", "all"))
    p.add_argument("--array-task", type=int, help="run this cell (0-based)")
    p.add_argument("--print-n-tasks", action="store_true", help="array size for sbatch")
    p.add_argument("--list", action="store_true", help="print every cell in this stage")
    p.add_argument("--dry-run", action="store_true", help="with --array-task, print the command only")
    p.add_argument("--shards", type=int, default=1,
                   help="split every cell into M tasks via the driver's --shard K/M (scheduling only, L114). "
                        "Sharded cells need a --replot pass once all their shards are done")
    p.add_argument("--pack", type=int, default=1,
                   help="one array task runs G consecutive tasks in turn, so short tasks add up to a "
                        "worthwhile job (L114)")
    p.add_argument("--arm", default="both", choices=("both", "switch"),
                   help="switch: run only the switching walker's chunks, one task per chunk (L118). "
                        "Valid for single-dwell cells; the reference comes from elsewhere")
    p.add_argument("--chunks", default=None, metavar="A:B",
                   help="with --arm switch, only chunks (layouts) A..B-1")
    p.add_argument("--replot", action="store_true",
                   help="summarise and plot each cell of the stage from the chunks on disk (no shards)")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="everything after this is appended to the driver command (e.g. --extra --shard 0/4)")
    args = p.parse_args()

    cells = expand(PLANS[args.plan])
    bases, rest = split_stages(cells)
    if args.stage == "base":
        tasks = [(c, None) for c in bases]
    elif args.stage == "rest":
        tasks = rest
    else:
        tasks = [(c, None) for c in cells]

    if args.arm == "switch":
        # A single-dwell cell has 2 sweep points, so its chunks enumerate as j = point * layouts
        # + layout and the switching ones are j < layouts. Shard j/(2 * layouts) is exactly chunk j.
        if args.replot or args.shards != 1:
            p.error("--arm switch picks its own shards; don't combine it with --shards or --replot")
        expanded = []
        for cell, base in tasks:
            if len(str(cell.get("dwells", "")).split(",")) != 1:
                p.error("--arm switch needs single-dwell cells")
            L = int(cell["layouts"])
            a, b = (int(v) for v in args.chunks.split(":")) if args.chunks else (0, L)
            expanded += [(cell, base, k, 2 * L) for k in range(max(a, 0), min(b, L))]
        tasks = expanded
        m = None
    else:
        m = 1 if args.replot else max(args.shards, 1)
        tasks = [(cell, base, k, m) for cell, base in tasks for k in range(m)]
    g = max(args.pack, 1)
    n_jobs = -(-len(tasks) // g)

    if args.print_n_tasks:
        print(n_jobs)
        return
    if args.list:
        print(f"plan {args.plan}: {len(cells)} cells, {len(bases)} reuse groups "
              f"-> stage {args.stage} has {len(tasks)} tasks in {n_jobs} array tasks")
        for i, (cell, base, k, mk) in enumerate(tasks):
            print(f"{i:4d}  {label(cell)}" + (f"  shard {k}/{mk}" if mk > 1 else "")
                  + (f"   [reuses {label(base)}]" if base else ""))
        return
    if args.array_task is None:
        p.error("give --array-task, --list or --print-n-tasks")
    if not 0 <= args.array_task < n_jobs:
        p.error(f"--array-task must be 0..{n_jobs - 1} for stage {args.stage}; got {args.array_task}")

    failed = 0
    for t in range(args.array_task * g, min((args.array_task + 1) * g, len(tasks))):
        cell, base, k, mk = tasks[t]
        cmd = [sys.executable, str(DRIVER), *flags(cell)]
        if base is not None:
            cmd += ["--reuse-reference", out_dir(base)]
        if args.replot:
            cmd += ["--replot"]
        elif mk > 1:
            cmd += ["--shard", f"{k}/{mk}"]
        cmd += args.extra
        print(f"task {t}/{len(tasks)}: {label(cell)}" + (f"  shard {k}/{mk}" if mk > 1 else ""), flush=True)
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            failed += subprocess.run(cmd, cwd=PROJECT_ROOT).returncode != 0
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
