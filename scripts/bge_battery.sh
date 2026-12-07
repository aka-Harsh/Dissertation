#!/bin/bash
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
BB="BAAI/bge-base-en-v1.5"
log(){ echo "=== $1: $(date +%H:%M) ==="; }
log "START bge battery"
$PY -m src.train.train_baseline --backbone "$BB" && echo "ok train"
log "train done"
$PY -m src.diagnostics.extract_embeddings --backbone "$BB" && echo "ok extract frozen"
$PY -m src.diagnostics.extract_embeddings --backbone "$BB" --finetuned && echo "ok extract ft"
log "extract done"
$PY -m src.diagnostics.run_diagnostics --backbone "$BB" && echo "ok diag frozen"
$PY -m src.diagnostics.run_diagnostics --backbone "$BB" --finetuned && echo "ok diag ft"
log "COMPLETE bge battery"
