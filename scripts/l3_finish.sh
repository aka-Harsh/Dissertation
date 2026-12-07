#!/bin/bash
set -u
PY=".venv/Scripts/python"
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
log(){ echo "=== $1: $(date +%H:%M) ==="; }
log "START l3_finish (GPU)"
# DeBERTa + E5 L3 at default lam_adv=1 (GPU, fast)
for BB in microsoft/deberta-v3-base intfloat/e5-large-v2; do
    $PY -m src.defense.dual_stream --backbone "$BB" --l3 && echo "ok l3 $BB"
done
# lam_adv tune on BERT: 0.3 and 0.5 (does gentler adversary recover clean acc?)
for LA in 0.3 0.5; do
    $PY -m src.defense.dual_stream --backbone bert-base-uncased --l3 --lam-adv "$LA" \
      && cp results/defense_l3_bert-base-uncased.json "results/defense_l3_bert-base-uncased_adv${LA}.json" \
      && echo "ok l3 bert lam_adv=$LA"
done
log "COMPLETE l3_finish"
