#!/bin/bash
# One-time setup on the MLP cluster. Run this ONCE from the head node (it's just
# downloads + pip, but be nice) or inside a short interactive srun session:
#   bash scripts/setup_cluster.sh
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"
mkdir -p logs

echo "== 1/3 Python venv =="
if [ ! -f .venv/bin/activate ]; then
    rm -rf .venv
    # ensurepip is broken/absent on some cluster pythons: create the venv
    # without pip, then bootstrap pip from PyPA.
    if ! python3 -m venv .venv 2>/dev/null; then
        python3 -m venv --without-pip .venv
    fi
fi
source .venv/bin/activate
if ! command -v pip >/dev/null 2>&1; then
    curl -sS https://bootstrap.pypa.io/get-pip.py | python
fi
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

echo "== 2/3 Ollama (user-space install, no root needed) =="
mkdir -p "$HOME/tools"
if [ ! -x "$HOME/tools/bin/ollama" ]; then
    curl -fL https://ollama.com/download/ollama-linux-amd64.tgz \
        | tar -xz -C "$HOME/tools"
fi
"$HOME/tools/bin/ollama" --version

# Models live in ~/.ollama/models by default (~13 GB for all three).
# If your home quota is tight, uncomment the next line and add it to ~/.bashrc,
# then re-pull on each node (scratch is node-local):
# export OLLAMA_MODELS=/disk/scratch/$USER/ollama

echo "== 3/3 Check quota =="
quota -s 2>/dev/null || df -h "$HOME" | tail -1

echo
echo "Setup done. Model pulls happen inside the GPU jobs (first run of each"
echo "sbatch script pulls what it needs). Next:"
echo "  sbatch scripts/build_dataset.sbatch          # Step 1 (CPU, ~30 min)"
echo "  sbatch scripts/silver_label.sbatch silver_pool   # Step 3 (GPU, ~20h, resumable)"
