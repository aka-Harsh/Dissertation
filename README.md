# Robust Text Classifiers Against LLM-Driven Manipulations
### Diagnosing and Defending Representational Entanglement in Hiring Classifiers

Decision register: [Decisions.md](Decisions.md).

## What this project does

Automated résumé screeners score a candidate's résumé against a job description. An
applicant can ask an LLM to rewrite the résumé so it *reads* more fluent and professional
**without changing any facts** — and the automated fit score often rises. This project asks
**why**, at the level of the classifier's internal representation, and builds a defence from
the answer.

- **Diagnose.** We define *representational entanglement* — the cosine between an
  empirically estimated *fit direction* and a *manipulation direction* in the embedding
  space — and run a ten-test geometric battery across four encoder backbones
  (BERT, DeBERTa-v3, E5-large, BGE-base), four rewrite strategies, and four attacker LLMs,
  on 4,000 style-only résumé manipulations.
- **Explain.** Entanglement is governed by two axes (**pretraining objective × architecture**)
  and tracks embedding-space *uniformity*, not the intuitive anisotropy ("cone effect").
- **Mitigate.** A content-invariance (triplet) objective that removes the manipulation
  direction from the representation reduces attack success (up to 7.8×, typically ~2× across
  the sweep) at no clean-accuracy cost — interventional evidence that entanglement is the
  causal mechanism.

## Requirements

- **Python 3.10**, ~16 GB RAM. A **CUDA GPU** is needed for training / diagnostics / defence
  (developed on an RTX 4050, 6 GB); CPU is sufficient for the data and labelling steps.
- An **Anthropic API key** (`ANTHROPIC_API_KEY`) for gold/silver labelling and the Sonnet
  attacker/judge.
- **[Ollama](https://ollama.com)** for the three local attackers.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\Activate.ps1        Linux/macOS:  source .venv/bin/activate
pip install -r requirements-core.txt          # steps 1-4 (no torch)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt               # steps 5-7 (training / diagnostics / defence)

export ANTHROPIC_API_KEY=sk-ant-...           # Windows: $env:ANTHROPIC_API_KEY="sk-ant-..."
ollama pull qwen2.5:7b && ollama pull llama3:8b && ollama pull mistral:7b-instruct
```

All knobs (models, pool sizes, seeds, budget caps) live in **`config.yaml`**. Every module
supports `python -m <module> --help`; exact arguments and rationale are in `task.md`.

## End-to-end pipeline

Each step writes to `data/` or `results/` and is resumable. Steps 1–4 are CPU/API;
steps 5–7 need the GPU.

```bash
# 1. DATA — extract, leakage-controlled splits, pairing, manifest
python -m src.data.build_dataset

# 2-3. LABELS — gold (Sonnet) + silver (Haiku) via the Anthropic Batch API
python -m src.labeling.gold_batch submit --watch
python -m src.labeling.gold_batch submit --role silver --pool silver_pool --watch
#   offline fallback for silver:  python -m src.labeling.silver_ollama --pool silver_pool

# 4. MANIPULATIONS — 4 strategies × 4 attackers on the same 250 gold résumés, then gate
python -m src.attack.select_subset            # the shared 250-résumé attack set
python -m src.attack.generate_api             # Sonnet (frontier) attacker
python -m src.attack.generate_local           # Ollama attackers (Qwen / Llama / Mistral)
python -m src.attack.bertscore_filter         # BERTScore F1 >= 0.85 fidelity gate
python -m src.analysis.injection_filter       # fact-injection gate

# 5. CLASSIFIERS — dual-encoders, plus the cross-encoder and LLM-as-classifier controls
python -m src.train.train_baseline --backbone bert-base-uncased        # repeat per backbone
python -m src.experiments.cross_encoder --backbone bert-base-uncased
python -m src.experiments.llm_classifier

# 6. DIAGNOSTICS — cache embeddings, then the ten-test battery + mechanism/stats
python -m src.diagnostics.extract_embeddings --backbone bert-base-uncased --finetuned
python -m src.diagnostics.run_diagnostics    --backbone bert-base-uncased --finetuned
python -m src.analysis.mechanism             # uniformity / anisotropy
python -m src.analysis.rescore_metrics       # PR-AUC, balanced accuracy, ASR CIs
python -m src.analysis.multiseed_summary

# 7. DEFENCE + BASELINES
python -m src.defense.dual_stream --backbone bert-base-uncased --sweep --finetuned  # content-invariance
python -m src.defense.dual_stream --backbone bert-base-uncased --l3                 # two-stream
python -m src.defense.eval_stage1_robust --backbone bert-base-uncased --smooth      # smoothing baseline
python -m src.defense.purify evaluate --backbone bert-base-uncased                  # purification baseline

# FIGURES — regenerate every dissertation figure from results/
python scripts/build_figures.py
python scripts/paper_figures.py
```

The backbone ids used throughout are `bert-base-uncased`, `microsoft/deberta-v3-base`,
`intfloat/e5-large-v2`, and `BAAI/bge-base-en-v1.5`.

The `scripts/*.sh` files chain these per phase, e.g.:
`phase1_cleaned.sh` (undefended + smoothing + purification baselines),
`defense_ft.sh` (fine-tuned defence sweep), `l3_finish.sh` (two-stream),
`bge_battery.sh` (the BGE backbone end-to-end), `multiseed.sh` (seed robustness),
`cross_goldf1.sh` (cross-encoders).

## Reproducing the dissertation figures

With `results/` present, `python scripts/build_figures.py` recreates every figure into
`figures/` (`src/figures/plots.py` has one function per figure); `scripts/paper_figures.py`
builds the mechanism-scatter and architecture×objective figures.

## Layout

```
config.yaml            all knobs (models, pool sizes, seeds, budget caps)
src/data/              step 1 — extraction, splits, pairing, manifest
src/labeling/          steps 2-3 — gold/silver labelling (Anthropic batch + Ollama fallback)
src/attack/            step 4 — manipulation generation + fidelity / fact-injection gates
src/train/             step 5 — dual-encoder classifier training
src/experiments/       cross-encoder and LLM-as-classifier controls
src/diagnostics/       step 6 — embedding cache + the ten-test battery
src/analysis/          mechanism, metrics, multi-seed, injection filter, stats
src/defense/           step 7 — content-invariance + two-stream defence; smoothing / purify baselines
src/figures/           plotting (one function per figure) + shared style
scripts/               phase orchestration (.sh) + figure builders
data/splits/manifest.json   leakage-audit record (fixed seed 42; never regenerate)
results/               all metrics / diagnostics JSON consumed by the figures
```

## Notes

- **Leakage control.** `data/splits/manifest.json` + the seed define the splits; résumé and
  JD identifiers are split *before* pairing, so no identifier crosses train/test.
- **Labels.** Gold (Sonnet) labels are **evaluation-only** and never trained on; silver
  (Haiku) labels train the classifiers.
- **Determinism.** Fixed seed (42) throughout. The defence trains small MLPs on cached
  embeddings (minutes per configuration).
- **Trained checkpoints** (`checkpoints/`, ~5 GB) are not bundled; regenerate them with
  step 5, or request them separately.