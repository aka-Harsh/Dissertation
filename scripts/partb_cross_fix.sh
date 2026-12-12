#!/bin/bash
# Re-run the two cross-encoders that failed under fp16 (DeBERTa-v3, E5-large), now with
# the bf16 fix. Waits for the multi-seed queue to finish first (single GPU, no overlap).
# BERT cross-encoder already succeeded (val AUROC 0.847) so it is not repeated.
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "WAIT for multi-seed queue (partb_queue) to finish"
while ! grep -q "COMPLETE partb queue" logs/partb_queue.log 2>/dev/null; do
    sleep 300
done
log "multi-seed done -> re-running DeBERTa + E5 cross-encoders (bf16)"

for BB in microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.experiments.cross_encoder --backbone "$BB" --train --diagnose && echo "ok cross-bf16 $BB"
    log "done $BB"
done
log "COMPLETE cross-encoder bf16 re-run"
