#!/bin/bash
# Part B queue: runs sequentially AFTER the BERT+DeBERTa cross-encoder job completes,
# so only one job ever touches the 6 GB GPU at a time.
#   1) E5-large cross-encoder (train + diagnose)   -- heavy
#   2) multi-seed retraining, 5 seeds x 3 backbones -- the long pole
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "WAIT for BERT+DeBERTa cross-encoder to finish"
while ! grep -q "COMPLETE partb cross-encoder" logs/partb_cross.log 2>/dev/null; do
    sleep 120
done
log "cross-encoder BERT+DeBERTa done -> starting E5 cross-encoder"

$PY -m src.experiments.cross_encoder --backbone intfloat/e5-large-v2 --train --diagnose \
    && echo "ok cross e5-large-v2"
log "E5 cross-encoder done"

log "START multi-seed (5 seeds)"
bash scripts/multiseed.sh "1 2 3 4 5"
log "COMPLETE partb queue"
