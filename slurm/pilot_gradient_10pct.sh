#!/bin/bash
# Third gradient pilot (L133), user request: 1 s dwell, 10% free, 0.5% capture efficiency
# (N = 200 finds), 500 receptors per cell. 500 molecules rather than the usual 200, because
# what is being read off is the ring-3 / ring-4 tail. Undepleted field (--batches 1).
# Usage: sbatch slurm/pilot_gradient_10pct.sh
#SBATCH --job-name=gradient-10pct
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -uo pipefail
ml python/3.12.1
source .venv/bin/activate
export NUMBA_CACHE_DIR=${L_SCRATCH_JOB:-/tmp}/nb_$SLURM_JOB_ID
export NUMBA_NUM_THREADS=8

python scripts/gradient_dose.py --out results/gradient/r500_n200_f10pct \
  --target-ring 4 --rings-beyond 2 --receptors-per-cell 500 --receptors-on all \
  --finds 200 --free-fraction 0.10 --dwell 1 --n 500 --batches 1 --t-max 100000

echo
echo "=== per-cell profile and diagnostics ==="
python - <<'PY'
import math
from pathlib import Path
import pandas as pd

RUNS = ["results/gradient/pilot_lambda",            # 500 rec, 1%, 5% free
        "results/gradient/r500_n200_f10pct",        # this pilot
        "results/gradient/grid_r500_n1000"]         # 500 rec, 0.1%, 5% free
rows = []
for d in RUNS:
    d = Path(d)
    prof = pd.read_csv(d / "profile.csv")
    prof = prof[prof.batch == prof.batch.min()].set_index("ring")
    pc = [prof.captured_this_batch.get(k, 0) / prof.n_cells.get(k, 1) for k in (1, 2, 3, 4)]
    m = pd.concat([pd.read_parquet(c) for c in sorted(d.glob("layout00/batch000/*.parquet"))])
    ratios = [round(pc[i] / pc[i + 1], 2) if pc[i + 1] > 0 else None for i in range(3)]
    lam = 20.5 / math.log(pc[0] / pc[1]) if pc[1] > 0 else float("nan")
    rows.append(dict(
        run=d.name, n=len(m),
        captured=round((m.outcome == "captured").mean(), 3),
        escaped=round((m.outcome == "escaped").mean(), 3),
        timeout=round((m.outcome == "timeout").mean(), 3),
        ring_share=[round(float(prof.captured_this_batch.get(k, 0)), 4) for k in (1, 2, 3, 4)],
        per_cell=[f"{v:.2e}" for v in pc],
        decay=ratios, lambda12_um=round(lam, 1) if lam == lam else None,
        cells_visited=round(float(m.n_cell_changes.mean()), 1),
        finds_med=float(m.n_finds.median()),
        t_med=round(float(m.t_end.median()), 1),
    ))
print(pd.DataFrame(rows).to_string(index=False))
PY

echo
echo "=== figure ==="
PYTHONPATH=scripts python scripts/plot_gradient_pilot.py \
  results/gradient/pilot_lambda results/gradient/r500_n200_f10pct \
  results/gradient/grid_r500_n1000 results/gradient/grid_r50_n100 \
  --out docs/figures/gradient_pilot
