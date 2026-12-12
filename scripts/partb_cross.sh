#!/bin/bash
# Part B: full cross-encoder train + diagnose (stronger-classifier test).
# BERT (fast) then DeBERTa (slow). E5-large is optional/heavy — run separately.
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "START partb cross-encoder"
for BB in bert-base-uncased microsoft/deberta-v3-base; do
    $PY -m src.experiments.cross_encoder --backbone "$BB" --train --diagnose && echo "ok cross $BB"
    log "done $BB"
done
log "COMPLETE partb cross-encoder"
