#!/bin/bash
# Phase 3 autopilot: when the defense pool + its BERTScore pass finish (end of
# phase2), run the DeBERTa repair and the Stage 4 defense experiments.
# Requires: torch >= 2.6 already installed (upgraded 2026-07-04).
set -u
PY=".venv/Scripts/python"
LOG="logs/phase3.log"
mkdir -p logs
exec >> "$LOG" 2>&1

echo "=== phase3 watcher start: $(date) ==="

# 1) wait for phase2's final artifact
until [ -f data/manipulated_defense/bertscore_report.json ]; do sleep 120; done
echo "=== defense pool + bertscore done: $(date) ==="
sleep 60

# 2) free VRAM held by ollama
for M in "qwen2.5:7b" "llama3:8b" "mistral:7b-instruct"; do
    curl -s http://localhost:11434/api/chat -d "{\"model\":\"$M\",\"keep_alive\":0,\"messages\":[]}" > /dev/null || true
done
sleep 20

# 3) DeBERTa repair: train -> embeddings (frozen + ft) -> diagnostics
$PY -u -m src.train.train_baseline --backbone microsoft/deberta-v3-base
echo "=== deberta trained (for real this time): $(date) ==="
$PY -u -m src.diagnostics.extract_embeddings --backbone microsoft/deberta-v3-base
$PY -u -m src.diagnostics.extract_embeddings --backbone microsoft/deberta-v3-base --finetuned
$PY -u -m src.diagnostics.run_diagnostics --backbone microsoft/deberta-v3-base
$PY -u -m src.diagnostics.run_diagnostics --backbone microsoft/deberta-v3-base --finetuned
echo "=== deberta stage 3 complete: $(date) ==="

# 4) defense-set embeddings for the other backbones (skips cached sets)
$PY -u -m src.diagnostics.extract_embeddings --backbone bert-base-uncased
$PY -u -m src.diagnostics.extract_embeddings --backbone intfloat/e5-large-v2
echo "=== defense embeddings cached: $(date) ==="

# 5) Stage 4: dual-stream sweeps (15 configs each; lambda1=0 = undefended baseline)
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -u -m src.defense.dual_stream --backbone "$BB" --sweep
done
echo "=== STAGE 4 DEFENSE RESULTS COMPLETE: $(date) ==="
