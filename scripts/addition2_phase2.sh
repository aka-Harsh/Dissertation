#!/bin/bash
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }
log "WAIT for bge battery"
while ! grep -q "COMPLETE bge battery" logs/bge_battery.log 2>/dev/null; do sleep 120; done
log "bge done -> mechanism study (all 4 encoders)"
$PY -m src.analysis.mechanism && echo "ok mechanism"
log "fuller cross-encoder diagnostics (BERT + DeBERTa)"
for BB in bert-base-uncased microsoft/deberta-v3-base; do
    $PY -m src.experiments.cross_encoder --backbone "$BB" --diagnose && echo "ok cross-fuller $BB"
done
log "COMPLETE addition2_phase2"
