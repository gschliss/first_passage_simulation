#!/bin/bash
# Interim break-even figures (L132): summarise only the cells whose two shards have both COMPLETED,
# then rebuild docs/figures/breakeven_1pct_50pct/. Never commits; slurm/breakeven_finish.sh does that.
# Usage: sbatch --begin=now+1hour slurm/breakeven_interim.sh <near-zero array id> <rest array id>
#SBATCH --job-name=breakeven-interim
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -uo pipefail
ml python/3.12.1
source .venv/bin/activate
export NUMBA_CACHE_DIR=${L_SCRATCH_JOB:-/tmp}/nb_$SLURM_JOB_ID
MARK=results/paper_2026_11_18/07_breakeven/.replotted
mkdir -p "$MARK"
# Rest-stage task t (with --shards 2) is shard t%2 of cell t/2, and cell t/2 is --replot task t/2.
done_cells=$(sacct -j "$(IFS=,; echo "$*")" -X -n -P --format=JobID,State \
  | awk -F'|' '$2=="COMPLETED" {split($1,a,"_"); n[int(a[2]/2)]++} END {for (c in n) if (n[c]==2) print c}' | sort -n)
k=0
for c in $done_cells; do
  [ -e "$MARK/$c" ] && continue
  python scripts/sweep.py --plan paper2_breakeven --stage rest --replot --array-task "$c" > /dev/null && touch "$MARK/$c" && k=$((k+1))
done
echo "replotted $k newly finished cells; $(ls "$MARK" | wc -l) of 200 summarised so far"
python scripts/paper2_figures.py --breakeven
