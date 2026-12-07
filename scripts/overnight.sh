#!/bin/bash
# Overnight GPU queue (run from project root with venv python).
# 1. wait for BERT training to release the GPU
# 2. Step 4: three local attackers, sequentially (one model in VRAM at a time)
# 3. Step 4b: defense-pool generation (rotated attackers)
# 4. BERTScore fidelity filtering for both sets
# Everything is checkpointed - if the machine dies, rerun this script.
set -u
PY=".venv/Scripts/python"
LOG="logs/overnight.log"
mkdir -p logs
exec >> "$LOG" 2>&1

echo "=== overnight queue start: $(date) ==="

# 1) wait for BERT training to finish
while true; do
    N=$(powershell.exe -NoProfile -Command \
        "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object {\$_.CommandLine -like '*train_baseline*'}).Count" | tr -d '\r')
    [ "${N:-0}" -eq 0 ] && break
    sleep 120
done
echo "=== BERT done, GPU free: $(date) ==="

# 2) Step 4 local attackers (sequential; each ~1,250 generations)
for MODEL in "qwen2.5:7b" "llama3:8b" "mistral:7b-instruct"; do
    echo "=== attacker $MODEL start: $(date) ==="
    $PY -u -m src.attack.generate_local --attacker "$MODEL"
    echo "=== attacker $MODEL done: $(date) ==="
done

# 3) Step 4b defense pool (~4,000 generations, rotated attackers)
echo "=== defense pool start: $(date) ==="
$PY -u -m src.attack.generate_local --defense
echo "=== defense pool done: $(date) ==="

# 4) BERTScore filtering (GPU, ~minutes)
$PY -u -m src.attack.bertscore_filter
$PY -u -m src.attack.bertscore_filter --defense

echo "=== overnight queue COMPLETE: $(date) ==="
