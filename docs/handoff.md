# Handoff: resuming this project in a new Claude Code session

Rewritten **2026-12-07**, at decision-log entry **L132**. (The previous version was written at L87 and
described the superseded free-D = 1 model; everything from L91 onward replaced it.)

Start a new session by asking Claude to read this file, then `docs/model_notes.md` (the decision log,
L1–L132), then `CLAUDE.md`. **Suggested first message:** "Read docs/handoff.md, docs/model_notes.md and
CLAUDE.md, then summarize where the project stands before doing anything."

Work moved to Stanford's **Sherlock** cluster at L100–L102 (2026-10-29) and has stayed there. On Sherlock,
read `/etc/agents/AGENTS.md` first — it is the cluster's own rulebook for automated tools.

---

## 1. Where everything is

Current working copy, on Sherlock:

| | Path |
|---|---|
| Checkout | `$OAK/Gavin/data/computation/first_passage_simulation` |
| Environment | `.venv/` **inside the checkout** (`ml python/3.12.1` first — the venv needs that module for `libpython3.12.so`) |
| Results | `results/`, a real directory inside the checkout on `$OAK` (~3.5 GB) |
| Figures | `docs/figures/` and `paper_figures/`, both **tracked in git** |
| GitHub | `https://github.com/gschliss/first_passage_simulation` — **public** since L101 |

Two deliberate departures from `docs/cluster.md`, which recommends a `$GROUP_HOME` venv and
`results/` symlinked to `$SCRATCH`: both the venv and `results/` live in the `$OAK` checkout. It has
worked through every sweep so far, but `$OAK` is "not designed for bursty or parallel job I/O", so if a
future array is much wider, move `results/` to `$SCRATCH` as §10 of `docs/cluster.md` describes.

Pushing from Sherlock uses a deploy key: the remote is `git@github-fpsim:...` with an `~/.ssh/config`
stanza for `github-fpsim`. Sherlock's system git is **1.8.3** — no `git -C`, and `GIT_SSH_COMMAND` is
silently ignored. The git identity is unset on this machine, so commit with
`-c user.name=gschliss -c user.email=4913489+gschliss@users.noreply.github.com` to match earlier commits.

Setting up somewhere else:

```bash
git clone https://github.com/gschliss/first_passage_simulation.git
cd first_passage_simulation
python3 -m venv .venv
.venv/bin/pip install --prefer-binary -e ".[dev]"    # --prefer-binary matters on old glibc (L113)
.venv/bin/python scripts/check_env.py                # 14 checks; exits non-zero on any failure
NUMBA_NUM_THREADS=8 .venv/bin/python -m pytest -q    # ~76 tests; the first run compiles Numba kernels
```

`results/` is gitignored and not on GitHub, so a fresh clone has the code and every figure but none of
the raw runs. On a cluster, build the venv in an `sh_dev` session, not on a login node.

## 2. The question and the model in one paragraph

How does the **dimensionality** of a diffusive search — Adam & Delbrück's "reduction of dimensionality" —
change the first-passage time to receptors in a packed lattice of cells?

- **Geometry:** HCP spheres in 3D (hexagonally packed disks in 2D), cell radius 10 µm, 0.5 µm gaps.
  Molecules start on a central source cell; targets are every cell in one ring; the cluster extends
  2 rings past the target ring.
- **Switching walker:** free 3D diffusion in the gaps alternates with 2D diffusion while bound to a
  membrane, set by a **free fraction** and a **bound dwell time**.
- **Control:** a **free-only walker at the same microscopic D** — it never binds. Since L91 both states
  diffuse at **D = 0.5 µm²/s**, so switching changes only the *dimensionality* of the search, not its
  speed. (Earlier runs matched the control on a measured D_eff instead; that control is not used now.)
- **Readout:** **t_20**, the time by which 20% of *all released* molecules are captured. Escapes and
  timeouts count as never arriving, so unlike a mean capture time it does not condition on capture.
  Also reported as a rate, **L²/(6 t_20)** µm²/s, with L = ring × 20.5 µm, which is comparable across
  rings and against D itself. Cumulative arrival curves accompany every cline.
- **Pairing:** both walkers run over shared receptor layouts; switching ÷ free-only ratios get 95% CIs by
  resampling layouts.

## 3. Standing conventions (since L125, `paper_instructions/2026_11_18.txt`)

| Parameter | Value |
|---|---|
| D, free and bound | **0.5 µm²/s** both (`configs/lattice3d.yaml`) |
| Free fraction | 5% unless swept |
| Bound dwell | 1 s unless swept |
| Receptors | **5000 per target cell** unless swept (the YAML default is 4000; plans pass 5000) |
| Capture radius | 2 nm (`--sizes 2`) |
| Capture rule | first passage (N = 1) unless efficiency is swept |
| Reference | free-only at a **fixed D = 0.5**, no calibration (`--skip-calibration --d-ref 0.5`) |
| Sampling | 1000 molecules × 20 layouts per arm |
| `t_max` | 100 000 s; **500 000 s** for dwells ≥ 100 s |
| Target rings | 1, 2, 3, 4 (separate runs) |
| Near-receptor stepping | `distance_fraction` **0.0625** (L94) |
| Figures | PDF only, each with a log-x and a linear-x panel |
| Stand-ins for zero | 0.01% free for "0% free", 0.1 ms for "0 dwell" (the config cannot express either limit) |

Local threads: `NUMBA_NUM_THREADS=8`. On a compute node, match the thread count to `--cpus-per-task`.

## 4. How to run things

**One cell, locally** — `scripts/dimension_experiment.py` is the driver; it runs both walkers, summarises
and plots:

```bash
NUMBA_NUM_THREADS=8 .venv/bin/python scripts/dimension_experiment.py \
  --config configs/lattice3d.yaml --n 200 --layouts 10 --sizes 2 --target-ring 2 \
  --receptors-per-cell 5000 --skip-calibration --d-ref 0.5 --dwells 1 --tag try
```

**A matrix, on the cluster** — a *plan* in `scripts/sweep.py` expands to cells, one cell per array task:

```bash
N=$(python scripts/sweep.py --plan paper2 --stage base --print-n-tasks)
sbatch --array=0-$((N-1))%40 slurm/submit_matrix.sh paper2 base
```

- **Stages:** `base` runs the cells that own a free-only reference, `rest` the cells that reuse one
  (submit with `--dependency=afterok:<base>`), `all` gives every cell its own reference.
- `--shards M` splits a cell across tasks and `--pack G` runs G tasks in turn; a `--replot` pass then
  summarises the sharded cells.
- **Plans now in `sweep.py`:** `matrix_d05` (the L96 report), `ring3_t2x` (+`_n5dwell`), `allrec_n5`
  (+`_ref`), `paper` / `paper_deff` / `paper_deff20` (the 11-02 set), **`paper2`, `paper2_deff`,
  `paper2_tortuosity`** (the current 11-18 set) and **`paper2_breakeven`** (L132).
- **Figures:** `scripts/paper2_figures.py` builds everything for the 11-18 set into
  `paper_figures/2026_11_18/` (`--breakeven` writes `docs/figures/breakeven_1pct_50pct/` instead).
  Older sets use `scripts/make_figures.sh`, `make_figures_paper.sh`, `make_figures_ring3.sh`.
- **Finish jobs** (`slurm/paper2_finish.sh`, `breakeven_finish.sh`) run after an array and rebuild the
  figures; `paper2_finish.sh` also commits and pushes, `breakeven_finish.sh` deliberately does not.
- **Validation:** `scripts/check_bp_dense.py` (Berg–Purcell on one sphere), `validate_3d_capture.py`,
  `check_kernel.py`, `check_capture.py`. `scripts/replay_molecule.py` re-simulates one stored molecule
  bit-for-bit and `animate_molecule.py` / `export_slicer.py` turn it into a movie or a Slicer scene.

## 5. Results so far

Details, numbers and figure paths are in the decision log; this is the shape of it.

**The D = 0.5 report (L96, `docs/report_d05.md`, ring 2 unless stated).** With the same D in both states
the switching walker still wins nearly everywhere, so **the effect is retention, not mobility** — the
bound state keeps molecules in the cluster and near the target. Deleting the bound state at unchanged D
(50% → 100% free) takes t_20 from 84 s to 297 s. The free-fraction crossover sits between 1% and 5% free;
switching is nearly density-independent while the free-only walker overtakes it between 1000 and 3000
receptors; the dwell penalty appears between 10 s and 100 s. **Capture efficiency is the sharpest axis:**
N = 1 → 10 finds moves switching 211 → 224 s while the free-only walker goes 297 s → undefined (5.5%
captured), because a free molecule leaves into 3D after every non-signalling find.

**Ring 3 at double t_max (L114–L116)** reproduced all of that one ring out, and **L119** showed that with
receptors on *every* cell the switching walker is absorbed by ring 1 almost immediately and reaches ring 3
only at a 600 s dwell.

**The paper sets.** The 11-02 experiments (L121–L124) and the revised 11-18 experiments (L125–L130) are
both complete: 589 finished cells under `results/paper_2026_11_18/`, 89 PDFs under
`paper_figures/2026_11_18/`. **Experiment 6, tortuosity (L130): D_eff is flat at ~0.31 µm²/s from 1 nm to
100 nm cell–cell gaps** (instantaneous D 0.422), rising to 0.385 at 2 µm; invisible cells give 0.50
throughout. Narrowing the gap below ~100 nm costs nothing further — tortuosity is set by the cell shapes,
not the gap width. The capture experiments' numbers live in the figures and `summary_*.csv`; the decision
log has no prose summary of them yet.

**Break-even free fractions (L132),** by log interpolation of experiment 1: **~5.1% free at ring 1** and
**~10.1% at ring 2**. The standing 5% therefore sits right at ring 1's break-even.

## 6. In flight right now (2026-12-07)

**L132, the break-even repeat.** Experiments 2–4 (dwell, receptor density, capture efficiency) repeated at
**1% free** (well below break-even) and **50% free** (well above), rings 1–2 only, standing conventions
otherwise. 200 new cells, switching arm only — every one reuses a finished 5% reference. Output
`results/paper_2026_11_18/07_breakeven/{1,50}pct_free/<exp>/`.

- Jobs: `55023176` (near-zero dwells, 8 cores) and `55023182` (everything else, 4 cores), both
  `--shards 2`; `55023363` (`breakeven_finish.sh`) is queued behind them and rebuilds the figures without
  committing.
- As of the rewrite, two tasks of `55023176` were still running and the rest had COMPLETED.
- `slurm/breakeven_interim.sh` can be submitted at any time to summarise only the cells whose two shards
  have both finished and redraw the interim figures.
- **Uncommitted in the working tree:** the L132 row in `docs/model_notes.md`, the `paper2_breakeven` plan
  in `scripts/sweep.py`, `--breakeven` in `scripts/paper2_figures.py`, both `slurm/breakeven_*.sh`, and
  the interim figures in `docs/figures/breakeven_1pct_50pct/`.

## 7. Gotchas found the hard way

- **Config hash.** `run_task` refuses a results folder made with a different config (the hash is in
  `runs_a2nm/config.json`). New config fields must be left out of `Config.to_dict()` at their defaults
  (see `finds_to_capture`, `on_cells`), or every earlier run stops matching. Scheduling-only flags
  (`--shard`, `--print-out-dir`, `--out-root`) never reach the config.
- **Free capture at 2 nm is step-size biased** (L93). At the old `distance_fraction` 0.125 it was ~16%
  low; at the production 0.0625 it is ~5% low. The bias hits free capture from 3D, not bound capture on
  the membrane, so it **understates the free-only reference and flatters switching**. Every result from
  L67 onward carries it.
- **Means condition on capture; t_20 does not.** Always report the fraction ever captured alongside any
  mean. Free-only walkers escape 11–35% at first passage and up to ~70% at 5 finds.
- **A censored curve is not a slow curve.** Where a capture curve plateaus below 0.20 the cell has no
  t_20 at all; where it plateaus below 1.0 the rest escaped. The 0.1%-free rows are the ones still
  censored by `t_max`.
- **Sherlock and the Mac are independent samples** (L114). Identical code gave 83.5% vs 75.8% reference
  capture at ring 2 — floating-point divergence between the two builds. Treated as noise by decision;
  cross-build comparisons carry it.
- **The free-only reference ignores the free fraction and the dwell *value***, but not the dwell *count*,
  `t_max`, ring, receptor count, `--finds`, `--d-ref`, `--n` or `--layouts`. That is what makes the base /
  rest staging work, and it is ~200x the cost of the switching arm, so it dominates every budget.
- **"Several code versions" merge warnings are usually expected** — scripts and plans change while an
  array runs. Check that `src/` did not change before dismissing one.
- **2D multi-find is not implemented;** the config validator rejects `finds_to_capture > 1` in 2D.
- **Movies on Sherlock** need `ml system; ml ffmpeg/5.0` — the 7.1 module has no libx264 (L131).
- **Scheduler etiquette:** at least 60 s between status checks, no polling loops, and job dependencies
  rather than waiting.

## 8. How the user likes to work

- **Decide modeling choices together.** Propose options with their trade-offs and wait for agreement
  before coding physics or design changes. Use click-through questions for real choices, and make every
  assumption visible so it can be audited.
- **Conceptual questions get conceptual answers.** When asked "why" or "where would X matter", answer and
  stop; don't launch or set up simulations unless asked.
- **Figures first, and immediately.** Show them as soon as they exist, make interim figures when asked for
  status, always include the cumulative capture curves, use log time axes, and commit and push every new
  figure right away — the user pulls them from GitHub to look at them.
- **Report problems plainly:** escape bias, censoring, noise, failed runs and fixes.
- **Log every decision and result** as a new row in `docs/model_notes.md`, then commit and push.
  Commit messages end with a `Co-Authored-By` line for Claude.
- Note that `CLAUDE.md`'s "about 200 molecules per condition" is the rule for **local exploratory runs**;
  cluster production has used 1000 molecules × 20 layouts since L121.

## 9. Open threads

From `docs/model_notes.md` ("Open decisions / next steps") and the recent entries:

- **L132 is unfinished:** two array tasks still running, figures not yet rebuilt from the full set, and
  nothing committed.
- The **1 nm half-step check** (tortuosity, L130) exists only as a 10-molecule pilot — inconclusive, never
  run at production size.
- **Dwell × capture efficiency** is still unexplored, and L96's efficiency result suggests that is where
  the effect lives.
- The **N = 5 density crossover** is above 10 000 receptors/cell at ring 2 and was never reached.
- **Multi-find in 2D** — the kernel change has not been made.
- **Ring distance ≠ Euclidean distance:** in ring k the centre-to-centre distance runs from ≈ k·20.5·√3/2
  to k·20.5 µm. The rate statistic uses k·20.5; whether to report both is still open.
- A **molecule-by-molecule comparison** of the Sherlock and Mac chunks would settle L114.
- Older items (decoy receptor layouts, adaptive-vs-fixed stepping at scale, δ = 10 nm vs 1 nm in the full
  lattice) are listed at the end of the decision log.
