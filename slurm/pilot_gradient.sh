#!/bin/bash
# Pilot for the gradient / receptor-depletion work (L133):
#   1. the full test suite, including the new depletion tests and the bit-for-bit check;
#   2. a smoke test of scripts/gradient_dose.py on a tiny cluster, to exercise the dose loop;
#   3. the measurement that matters: the undepleted arrival profile by ring at 500 receptors
#      per cell and 1% capture efficiency, which gives the capture length lambda.
# Usage: sbatch slurm/pilot_gradient.sh
#SBATCH --job-name=gradient-pilot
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

echo "=== 1. tests ==="
python -m pytest -q
echo "pytest exit $?"

echo
echo "=== 2. dose-loop smoke test (tiny cluster, 3 batches) ==="
python scripts/gradient_dose.py --out results/gradient/smoke \
  --target-ring 1 --rings-beyond 1 --receptors-per-cell 50 --finds 2 \
  --n 100 --batches 3 --t-max 200 --max-deplete 0.2

echo
echo "=== 3. lambda pilot: ring 4 cluster, 500 receptors, 1% efficiency, undepleted ==="
python scripts/gradient_dose.py --out results/gradient/pilot_lambda \
  --target-ring 4 --rings-beyond 2 --receptors-per-cell 500 --receptors-on all \
  --finds 100 --free-fraction 0.05 --dwell 1 --n 200 --batches 1 --t-max 100000

echo
echo "=== profile ==="
column -s, -t < results/gradient/pilot_lambda/profile.csv
