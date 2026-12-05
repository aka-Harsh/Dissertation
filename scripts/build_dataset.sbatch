#!/bin/bash
# STEP 1 — one-shot extraction. CPU only, needs internet (HF download).
# Usage:  sbatch scripts/build_dataset.sbatch [--smoke]
#SBATCH --job-name=build-dataset
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/dissertation}"
source .venv/bin/activate

python -m src.data.build_dataset "$@"
