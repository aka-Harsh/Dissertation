#!/bin/bash
# Clean Part B run. Sequential on the single GPU:
#   1) multi-seed SEED 1 only -> combined with the canonical run = 2 independent seeds
#      per backbone (user decision 2026-07-14: E5 at ~3.7h/epoch made 3 seeds ~4 days;
#      2 seeds is enough to show the findings replicate; 3+ is future work).
#   2) cross-encoder bf16, all 3 backbones (train + diagnose), trained identically
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "START partb_run: multiseed(seed 1 only) + cross-encoder bf16"

# 1) multi-seed seed 1 (skips already-done seed1 BERT/DeBERTa; runs E5; then aggregates
#    canonical + seed1 = 2 seeds via multiseed_summary)
bash scripts/multiseed.sh "1"
log "multiseed done"

# 2) cross-encoder bf16 — all three, trained the same way for a clean comparison
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    SLUG=$($PY -c "from src.train.train_baseline import slugify; print(slugify('$BB'))")
    if [ -f "results/cross_encoder_diag_${SLUG}.json" ]; then
      echo "skip cross $SLUG (already present)"; continue
    fi
    $PY -m src.experiments.cross_encoder --backbone "$BB" --train --diagnose && echo "ok cross-bf16 $BB"
    log "done cross $BB"
done
log "COMPLETE partb_run"
