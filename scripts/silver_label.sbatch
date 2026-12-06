#!/bin/bash
# STEP 3 — silver labeling with qwen2.5:7b via Ollama on one GPU.
# Fully resumable: if the job hits the partition time limit or dies, just
# resubmit the same command — it continues from the per-row checkpoint.
#
# Usage:
#   sbatch scripts/silver_label.sbatch silver_pool     # ~16-20h
#   sbatch scripts/silver_label.sbatch val_pairs       # ~2h
#   sbatch scripts/silver_label.sbatch silver_eval     # ~3-4h
#
#SBATCH --job-name=silver-label
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
POOL="${1:?usage: sbatch silver_label.sbatch <silver_pool|val_pairs|silver_eval>}"

cd "${SLURM_SUBMIT_DIR:-$HOME/dissertation}"
source .venv/bin/activate
export PATH="$HOME/tools/bin:$PATH"

# Start Ollama on this node, bound to localhost. Clean it up on exit.
export OLLAMA_HOST=127.0.0.1:11434
ollama serve > "logs/ollama-${SLURM_JOB_ID}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

# wait for the server to come up
for i in $(seq 1 30); do
    curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break
    sleep 2
done

ollama pull qwen2.5:7b     # no-op if already in OLLAMA_MODELS

python -m src.labeling.silver_ollama --pool "$POOL"
