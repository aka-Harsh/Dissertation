#!/bin/bash
# Phase 1: re-run everything that touches manipulations on the CLEANED data,
# so Stage 4 / ASR results are consistent with the cleaned diagnostics.
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }

log "START phase1 cleaned re-run"

# 1) undefended ASR (stage1_robust) — 3 backbones
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.eval_stage1_robust --backbone "$BB" && echo "ok robust $BB"
done
log "robust done"

# 2) randomized smoothing — 3 backbones
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.eval_stage1_robust --backbone "$BB" --smooth && echo "ok smooth $BB"
done
log "smoothing done"

# 3) purification eval — 3 backbones (purified texts already cached)
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.purify evaluate --backbone "$BB" && echo "ok purify $BB"
done
log "purify done"

# 4) dual-stream defense sweep — 3 backbones (cleaned defense pool + cleaned eval)
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.dual_stream --backbone "$BB" --sweep && echo "ok defense $BB"
done
log "defense done"

# 5) imbalance-aware metrics + ASR (PR-AUC unaffected; ASR now cleaned)
$PY -m src.analysis.rescore_metrics && echo "ok rescore"
log "COMPLETE phase1"
