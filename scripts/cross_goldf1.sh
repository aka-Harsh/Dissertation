#!/bin/bash
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
for BB in bert-base-uncased microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.experiments.cross_encoder --backbone "$BB" --diagnose && echo "ok rediag $BB"
done
echo "=== COMPLETE cross_goldf1: $(date +%H:%M) ==="
