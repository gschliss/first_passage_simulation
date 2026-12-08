#!/bin/bash
# Second gradient pilot (L133): the first one showed 500 receptors + 1% efficiency reaches only
# ring 2, so bracket the operating point over receptors per cell x finds to capture. Undepleted
# profiles only (--batches 1): what is wanted is the capture length, not a dose series.
# Usage: sbatch slurm/pilot_gradient_grid.sh
#SBATCH --job-name=gradient-grid
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -uo pipefail
ml python/3.12.1
source .venv/bin/activate
export NUMBA_CACHE_DIR=${L_SCRATCH_JOB:-/tmp}/nb_$SLURM_JOB_ID
export NUMBA_NUM_THREADS=8

for spec in "500 1000" "100 100" "50 100" "100 1000"; do
  set -- $spec
  rec=$1; finds=$2
  echo "=== $rec receptors/cell, $finds finds ==="
  timeout 3000 python scripts/gradient_dose.py --out "results/gradient/grid_r${rec}_n${finds}" \
    --target-ring 4 --rings-beyond 2 --receptors-per-cell "$rec" --receptors-on all \
    --finds "$finds" --free-fraction 0.05 --dwell 1 --n 100 --batches 1 --t-max 500000 \
    || echo "  (stopped: too slow or failed)"
done

echo
echo "=== summary ==="
python - <<'PY'
import glob, math
from pathlib import Path
import pandas as pd

rows = []
for d in sorted(glob.glob("results/gradient/grid_r*_n*")) + ["results/gradient/pilot_lambda"]:
    p = Path(d) / "profile.csv"
    if not p.exists():
        continue
    prof = pd.read_csv(p)
    share = prof.set_index("ring").captured_this_batch
    chunk = sorted(Path(d).glob("layout00/batch000/*.parquet"))
    m = pd.concat([pd.read_parquet(c) for c in chunk]) if chunk else None
    lam = math.nan
    if share.get(1, 0) > 0 and share.get(2, 0) > 0:
        lam = 20.5 / math.log(share[1] / share[2])
    rows.append(dict(
        run=Path(d).name,
        captured=None if m is None else round((m.outcome == "captured").mean(), 3),
        escaped=None if m is None else round((m.outcome == "escaped").mean(), 3),
        timeout=None if m is None else round((m.outcome == "timeout").mean(), 3),
        **{f"ring{k}": round(float(share.get(k, 0)), 4) for k in (1, 2, 3, 4)},
        lambda_um=None if math.isnan(lam) else round(lam, 1),
        cells_visited=None if m is None else round(float(m.n_cell_changes.mean()), 1),
        finds_med=None if m is None else float(m.n_finds.median()),
        t_med=None if m is None else round(float(m.t_end.median()), 1),
    ))
print(pd.DataFrame(rows).to_string(index=False))
PY
