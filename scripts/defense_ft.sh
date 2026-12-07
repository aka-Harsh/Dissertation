#!/bin/bash
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }
log "START defense_ft"
# 1) extract the missing defense_* embeddings for fine-tuned models (skips cached sets)
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.diagnostics.extract_embeddings --backbone "$BB" --finetuned && echo "ok extract-ft $BB"
done
log "extract done"
# 2) defense sweep on the fine-tuned (more-entangled) embedding space
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.dual_stream --backbone "$BB" --finetuned --sweep && echo "ok defense-ft $BB"
done
log "COMPLETE defense_ft"
