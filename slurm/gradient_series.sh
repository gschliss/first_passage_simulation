#!/bin/bash
# First real dose series for gradient formation (L133), user request: 500 receptors per cell,
# 0.1% capture efficiency (N = 1000 finds), 10% free, 1 s dwell, receptors on every cell except
# the source, cluster out to ring 6. Permanent capture-only depletion, dose stepped so no cell
# loses more than 5% of its receptors per batch. Flux 1 molecule/s only sets the time axis
# (t = dose / flux), so it can be rescaled afterwards without re-running.
# Usage: sbatch slurm/gradient_series.sh
#SBATCH --job-name=gradient-series
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -uo pipefail
ml python/3.12.1
source .venv/bin/activate
export NUMBA_CACHE_DIR=${L_SCRATCH_JOB:-/tmp}/nb_$SLURM_JOB_ID
export NUMBA_NUM_THREADS=16

OUT=results/gradient/series_r500_n1000_f10pct

python scripts/gradient_dose.py --out "$OUT" \
  --target-ring 4 --rings-beyond 2 --receptors-per-cell 500 --receptors-on all \
  --finds 1000 --free-fraction 0.10 --dwell 1 --n 500 --chunks 1 \
  --batches 25 --max-deplete 0.05 --flux 1.0 --t-max 100000

echo
echo "=== profile ==="
python -c "
import pandas as pd
p = pd.read_csv('$OUT/profile.csv')
p = p[p.ring <= 4]
print(p.pivot_table(index=['batch','dose','t_s'], columns='ring',
                    values=['per_cell_cumulative','available']).round(4).to_string())
"

echo
echo "=== figure ==="
PYTHONPATH=scripts python scripts/plot_gradient_time.py "$OUT" --out docs/figures/gradient_time
