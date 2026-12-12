#!/bin/bash
# Part B: multi-seed retraining -> re-diagnose, for training-randomness error bars.
# For each seed x backbone: train the dual-encoder, extract ft embeddings, run the
# diagnostic battery, then delete the bulky per-seed embeddings + checkpoint (the
# small diagnostics_{slug}__seedN_ft.json is all we keep).
#
# Usage: bash scripts/multiseed.sh "1 2 3 4 5"
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
SEEDS="${1:-1 2 3 4 5}"
BACKBONES=(bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2)
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "START multiseed (seeds: $SEEDS)"
for S in $SEEDS; do
  SFX="__seed${S}"
  for BB in "${BACKBONES[@]}"; do
    SLUG=$($PY -c "from src.train.train_baseline import slugify; print(slugify('$BB'))")
    # resumable: skip a seed/backbone whose diagnostics already exist (survives reboots)
    if [ -f "results/diagnostics_${SLUG}${SFX}_ft.json" ]; then
      echo "skip seed $S $SLUG (diagnostics already present)"; continue
    fi
    log "seed $S $SLUG train"
    $PY -m src.train.train_baseline --backbone "$BB" --seed "$S" --suffix "$SFX" || { echo "FAIL train $BB seed $S"; continue; }
    $PY -m src.diagnostics.extract_embeddings --backbone "$BB" --finetuned --suffix "$SFX" || { echo "FAIL extract $BB seed $S"; continue; }
    $PY -m src.diagnostics.run_diagnostics --backbone "$BB" --finetuned --suffix "$SFX" || { echo "FAIL diag $BB seed $S"; continue; }
    echo "ok seed $S $SLUG -> results/diagnostics_${SLUG}${SFX}_ft.json"
    # reclaim disk: per-seed embeddings + checkpoint are large and no longer needed
    rm -rf "data/embeddings/${SLUG}${SFX}_ft" "checkpoints/${SLUG}${SFX}"
  done
done
log "aggregate"
$PY -m src.analysis.multiseed_summary && echo "ok multiseed summary"
log "COMPLETE multiseed"
