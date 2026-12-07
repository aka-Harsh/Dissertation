#!/bin/bash
# Phase 2 autopilot: as soon as the mistral attacker finishes, grab the GPU for
# the science-critical path (training -> embeddings -> diagnostics), THEN hand
# it back to the defense-pool generation overnight.
set -u
PY=".venv/Scripts/python"
LOG="logs/phase2.log"
mkdir -p logs
exec >> "$LOG" 2>&1

echo "=== phase2 watcher start: $(date) ==="

# 1) wait for mistral's last output file
until [ -f data/manipulated/multi_pass_mistral.parquet ]; do sleep 60; done
echo "=== mistral attacker complete: $(date) ==="
sleep 30

# 2) stop the old overnight chain (bash first so it can't advance, then python)
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | Where-Object {\$_.CommandLine -like '*overnight.sh*'} | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" || true
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object {\$_.CommandLine -like '*generate_local*'} | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }" || true

# 3) unload ollama models so VRAM is free for training
for M in "qwen2.5:7b" "llama3:8b" "mistral:7b-instruct"; do
    curl -s http://localhost:11434/api/chat -d "{\"model\":\"$M\",\"keep_alive\":0,\"messages\":[]}" > /dev/null || true
done
sleep 20
echo "=== GPU reclaimed, training starts: $(date) ==="

# 4) BERTScore the evaluation manipulations (adds excluded column, D12)
$PY -u -m src.attack.bertscore_filter

# 5) train remaining backbones
$PY -u -m src.train.train_baseline --backbone microsoft/deberta-v3-base
echo "=== deberta trained: $(date) ==="
$PY -u -m src.train.train_baseline --backbone intfloat/e5-large-v2
echo "=== e5 trained: $(date) ==="

# 6) embedding cache: 3 backbones x {frozen, fine-tuned}
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -u -m src.diagnostics.extract_embeddings --backbone "$BB"
    $PY -u -m src.diagnostics.extract_embeddings --backbone "$BB" --finetuned
done
echo "=== embeddings cached: $(date) ==="

# 7) the 10-diagnostic battery, all six combinations
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -u -m src.diagnostics.run_diagnostics --backbone "$BB"
    $PY -u -m src.diagnostics.run_diagnostics --backbone "$BB" --finetuned
done
echo "=== DIAGNOSTICS COMPLETE (headline results exist): $(date) ==="

# 8) hand the GPU back: defense pool + its BERTScore pass
$PY -u -m src.attack.generate_local --defense
$PY -u -m src.attack.bertscore_filter --defense
echo "=== phase2 COMPLETE: $(date) ==="
