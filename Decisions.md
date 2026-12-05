# Dissertation: Robust Text Classifiers Against LLM-Driven Manipulations
## "Diagnosing and Defending Representational Entanglement in Hiring Classifiers"

---

## FINAL STATUS (project complete, 2026)

Implemented and written up in full. Outcomes vs. the plan below:

- **Encoders: four** — BERT, DeBERTa-v3, E5-large, and **BGE-base** (a second
  contrastive/retrieval encoder added to give the objective axis two families per side:
  two masked-LM vs two contrastive).
- **Diagnosis.** Entanglement is real and significant but governed by **two axes**
  (pretraining objective × architecture): contrastive/retrieval encoders (E5, BGE) entangle
  as dual-encoders; masked-LM encoders (BERT, DeBERTa) do not; cross-attention surfaces it
  in every encoder.
- **Mechanism.** Entanglement tracks embedding-space **uniformity** (Spearman ρ = −0.80
  across the four encoders — reported as *suggestive, not significant*, exact p ≈ 0.17); the
  anisotropy "cone-effect" is not supported.
- **Control.** A frontier LLM used directly as the classifier is immune to pure-style
  rewriting (0.9% ASR) but fooled by fabrication → the flaw is in the encoder representation,
  not the task.
- **Defence.** A content-invariance (triplet) objective + a two-stream disentangled variant
  reduce attack success by **up to 7.8× (best configuration), typically ~2× across the
  hyperparameter sweep**, at no clean-accuracy cost; operating points are selected on
  validation, not on the evaluation attack set. Surface baselines fail: randomised smoothing
  does not help, input purification **backfires**.
- **Honest negatives reported:** entanglement does not *predict* per-condition attack
  success; the mechanism rests on four encoders; single domain; LLM-derived labels.
---

## DECISION REGISTER (locked 2026-07-03)

| # | Decision | Rationale |
|---|---|---|
| D1 | Dataset: `lang-uk/recruitment-dataset-*-english` (Djinni). One-shot extraction with reserves; raw corpus discarded after. Split manifest saved for reproducibility. | Same underlying data as the proposal's Stereotypes-in-LLMs dataset. Corpus is a quarry, not a deliverable. |
| D2 | Splits: **70/15/15** (train/val/test) by `resume_id` AND `jd_id` **before pairing**. | Matches proposal; val split needed for early stopping (v1's 70/30 had no val). |
| D3 | Negatives: 70% random different-keyword + **30% hard negatives** (different keyword, same keyword family). | Pure random negatives are trivially easy; classifier would learn topic matching only. |
| D4 | Gold labels: 1,000 test pairs via `claude-sonnet-4-6`, **Anthropic Batch API** (50% discount). Silver labels: qwen2.5:7b via Ollama. | Budget: batch keeps total API spend ≈ £11–14 of the £25 cap. |
| D5 | Third attacker = **mistral:7b-instruct** (resolves v1 "TBD"; matches proposal's attacker set). | Already in the Ollama pull list; no contradiction with Step 5 note. |
| D6 | All 4 attackers manipulate the **same 250 gold resumes** (not disjoint 250s). | Cross-model transfer (diagnostic 8) is otherwise confounded by resume subset. Same total cost: 250 × 4 × 4 = 4,000 pairs. |
| D7 | **Step 4b added**: defense training pool = ~2,000 train-split pairs manipulated by local attackers only. The gold-derived 4,000 pairs are evaluation-only. | v1 had no training data for Stage 4 — training the defense on the gold test set would be leakage that invalidates the headline result. |
| D8 | Detector A direction estimated with **5-fold CV**: direction from 4/5 of pairs, AUROC scored on held-out 1/5. | Scoring the same pairs used to compute the direction inflates AUROC. |
| D9 | Representations: (a) resume-only embedding, (b) **dual-encoder pair vector** `[jd, resume, jd−resume]`. No naive joint text concat (512-token truncation destroys it). | fit_direction is most meaningful in the pair space; fit is a property of the pair. |
| D10 | Mahalanobis (Detector B): fit on **silver-train original embeddings**; **PCA mandatory** (N ≈ 5,000 vs d up to 1,024). | Per-cell original sets (250) are far below embedding dim. |
| D11 | NN-contamination (diagnostic 10): neighbour pool = silver 5,000, fraction **silver-labeled** fit. | Gold labels exist only on test; v1 referenced labels the pool doesn't have. |
| D12 | BERTScore < 0.85 pairs are **excluded** from all diagnostics; per-cell exclusion counts reported. | Follows Xu et al. (2024) convention cited in the paper. |
| D13 | Labeler–attacker circularity (Claude labels + Claude attacks; qwen labels + qwen attacks) acknowledged; per-attacker results checked for anomalies vs the "clean" attackers (llama, mistral). | Cannot be fully removed within budget; must be a stated limitation. |
| D14 | Dropped from proposal: Mistral-7B backbone (→ DeBERTa-v3-base), TextAttack calibration baselines, OpenIntro callback dataset. | Document as scoped deviations in the write-up. |
| D15 | **Compute = local laptop** (RTX 4050 6 GB, i5-13450HX, 16 GB RAM) — MLP cluster deferred (home-dir I/O errors, likely quota; can be revisited). | All GPU estimates below re-baselined for the 4050; 7B Q4 models partially offload to CPU |
| D16 | **Silver labels via claude-haiku-4-5 Batch API** (~$9, ~1h), not local qwen (~2.5–3 days on the 4050). qwen stays attacker-only. | Removes the qwen labeler↔attacker circularity from D13 entirely; frees the local GPU for attack generation. Ollama backend kept in code as a zero-cost fallback (`silver.backend` in config). |

Budget: gold ≈ $3–5, Haiku silver ≈ $8–10, Sonnet attacker ≈ $10–12 (all batched).
Total ≈ $21–27 ≈ £17–21 of £25.

