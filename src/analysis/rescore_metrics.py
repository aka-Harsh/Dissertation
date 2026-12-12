"""Analysis A (light GPU): re-score the evaluation sets to get per-pair
probabilities, then compute the imbalance-aware metrics and exact CIs the paper
needs. Writes results/analysis_metrics.json.

  - PR-AUC (average precision) + balanced accuracy on gold (per backbone)
  - attack-success-rate per cell WITH Wilson 95% binomial CIs and success counts
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from transformers import AutoTokenizer

from src.common.utils import load_config
from src.defense.eval_stage1_robust import scores
from src.train.train_baseline import DualEncoderClassifier, make_collate, slugify

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONES = ["bert-base-uncased", "microsoft/deberta-v3-base", "intfloat/e5-large-v2"]


def wilson(k, n, z=1.96):
    """Wilson score 95% CI for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - half), min(1.0, c + half))


def cluster_bootstrap_ci(records, n_boot=5000, seed=42):
    """Cluster-bootstrap 95% CI for pooled ASR, resampling BASE RESUMES (not pairs).

    Each base resume appears in up to 16 cells (4 strategies x 4 attackers), so its
    ~16 not-fit trials are correlated; a naive binomial CI over all pairs understates
    uncertainty (pseudo-replication). We resample resume clusters with replacement and
    recompute the pooled rate. `records` = list of (resume_id, success_bool)."""
    if not records:
        return (0.0, 0.0), 0
    rng = np.random.default_rng(seed)
    by_res = {}
    for rid, s in records:
        by_res.setdefault(rid, []).append(bool(s))
    clusters = list(by_res.values())
    m = len(clusters)
    rates = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, m, m)
        k = tot = 0
        for j in pick:
            c = clusters[j]
            k += sum(c); tot += len(c)
        rates[b] = k / tot if tot else 0.0
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return (float(lo), float(hi)), m


def main():
    cfg = load_config()
    R = Path(cfg["paths"]["results_dir"])
    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    out = {}

    gold = pd.concat([pd.read_parquet(p)
                      for p in sorted((Path(cfg["paths"]["gold_dir"])).glob("gold_*.parquet"))],
                     ignore_index=True).dropna(subset=["label_gold"])
    gold["label_gold"] = gold["label_gold"].astype(int)

    for bb in BACKBONES:
        slug = slugify(bb)
        ck = torch.load(Path(cfg["paths"]["checkpoints_dir"]) / slug / "best.pt",
                        map_location=DEVICE, weights_only=False)
        model = DualEncoderClassifier(bb).to(DEVICE)
        model.load_state_dict(ck["model"]); model.eval()
        thr = ck["threshold"]
        tok = AutoTokenizer.from_pretrained(bb)
        col = make_collate(tok, bb, cfg["training"]["max_length"])
        bs = 4 if "large" in bb.lower() else 8

        # ---- gold: PR-AUC + balanced accuracy ----
        p_gold = scores(model, tok, col, gold.jd_text.tolist(),
                        gold.resume_text.tolist(), bs)
        y = gold.label_gold.values
        entry = {
            "roc_auc": float(roc_auc_score(y, p_gold)),
            "pr_auc": float(average_precision_score(y, p_gold)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p_gold >= thr)),
            "positive_rate": float(y.mean()),
        }

        # ---- ASR per cell with success counts + Wilson CI ----
        cells = {}
        tot_k = tot_n = 0
        records = []  # (base resume_id, success) over not-fit pairs, for cluster CI
        for p in sorted(manip_dir.glob("*.parquet")):
            if p.name == "manip_subset.parquet":
                continue
            df = pd.read_parquet(p)
            if "excluded" in df.columns:
                df = df[~df.excluded]
            yy = df.label_gold.astype(int).values
            po = scores(model, tok, col, df.jd_text.tolist(),
                        df.resume_text_original.tolist(), bs) >= thr
            pm = scores(model, tok, col, df.jd_text.tolist(),
                        df.resume_text_manipulated.tolist(), bs) >= thr
            nf = yy == 0
            succ = ~po & pm
            # base resume id: prefer explicit column, else middle field of pair_id
            if "resume_id" in df.columns:
                rids = df.resume_id.astype(str).values
            else:
                rids = df.pair_id.astype(str).str.split("-").str[1].values
            for s, rid in zip(succ[nf], rids[nf]):
                records.append((rid, bool(s)))
            k = int(succ[nf].sum()); n = int(nf.sum())
            lo, hi = wilson(k, n)
            cells[p.stem] = {"successes": k, "n_notfit": n,
                             "asr": k / n if n else 0.0, "ci95": [lo, hi]}
            tot_k += k; tot_n += n
        lo, hi = wilson(tot_k, tot_n)
        (clo, chi), n_clusters = cluster_bootstrap_ci(records)
        entry["asr_pooled"] = {"successes": tot_k, "n_notfit": tot_n,
                               "asr": tot_k / tot_n, "ci95_wilson": [lo, hi],
                               "ci95_cluster": [clo, chi], "n_base_resumes": n_clusters}
        entry["cells"] = cells
        out[slug] = entry
        print(f"{slug:18s} ROC {entry['roc_auc']:.3f}  PR-AUC {entry['pr_auc']:.3f}  "
              f"balAcc {entry['balanced_accuracy']:.3f}  |  pooled ASR "
              f"{entry['asr_pooled']['asr']:.3f}  Wilson[{lo:.3f},{hi:.3f}]  "
              f"cluster[{clo:.3f},{chi:.3f}]  ({tot_k}/{tot_n}, {n_clusters} resumes)")

    (R / "analysis_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {R/'analysis_metrics.json'}")


if __name__ == "__main__":
    main()
