#!/bin/bash
# Last step of the break-even runs (L132): once both simulation arrays have ended, summarise every cell
# whose shards both COMPLETED and build the figures and tables for experiments 2-4 at 1 / 5 / 50% free,
# rings 1-2, into docs/figures/breakeven_1pct_50pct/. Does not commit: review, then commit by hand.
# Usage: sbatch --dependency=afterany:<near-zero>:<rest> slurm/breakeven_finish.sh <near-zero> <rest>
#SBATCH --job-name=breakeven-finish
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x_%j.out
set -uo pipefail
bash slurm/breakeven_interim.sh "$@"
