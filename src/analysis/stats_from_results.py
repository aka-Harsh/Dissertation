"""Analysis A (no new compute): derive the extra statistics the paper needs
from the existing results/*.json files. Writes results/analysis_stats.json.

Produces:
  - frozen vs fine-tuned classifier comparison (Q1)
  - paired Wilcoxon tests for every architecture pair (entanglement)
  - cross-model & cross-strategy transfer retention per backbone (diag 7,8)
  - SVD low-dimensionality summary (diag 9)
  - layer-wise probing depth trend (diag 1)
  - Cohen's d effect sizes on the fit-score delta (diag 6)
  - labeler-attacker circularity breakdown
  - multiple-comparison accounting
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from src.common.utils import load_config

BACKBONES = {"bert-base-uncased": "BERT", "deberta-v3-base": "DeBERTa-v3",
             "e5-large-v2": "E5-large"}
ATTACKERS = ["qwen", "llama", "mistral", "sonnet"]
LABELER_ATTACKERS = {"qwen", "sonnet"}   # also used as labelers -> circularity risk


def load(name, results):
    p = results / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cell_cos(diag):
    """{cell_key: entanglement_cosine} for the pair representation."""
    return {k: v["reps"]["pair"]["entanglement_cosine"] for k, v in diag["cells"].items()}


def main():
    cfg = load_config()
    R = Path(cfg["paths"]["results_dir"])
    out = {}

    # ---- Q1: frozen (defense lambda1=0) vs fine-tuned classifier ----
    fvf = {}
    for slug, name in BACKBONES.items():
        base = load(f"baseline_{slug}", R)
        dfn = load(f"defense_{slug}", R)
        ft = base["eval"]["gold_1000"]["auroc"] if base else None
        frozen = None
        if dfn:
            z = [c for c in dfn["configs"] if c["lambda1"] == 0]
            frozen = z[0]["clean"]["auroc"] if z else None
        fvf[name] = {"frozen_auroc": frozen, "finetuned_auroc": ft,
                     "gain": (ft - frozen) if (ft and frozen) else None}
    out["frozen_vs_finetuned"] = fvf

    # ---- architecture entanglement: paired Wilcoxon for every pair ----
    ft_diag = {s: load(f"diagnostics_{s}_ft", R) for s in BACKBONES}
    arch = {}
    for a, b in combinations(BACKBONES, 2):
        da, db = ft_diag[a], ft_diag[b]
        keys = sorted(set(cell_cos(da)) & set(cell_cos(db)))
        va = np.array([cell_cos(da)[k] for k in keys])
        vb = np.array([cell_cos(db)[k] for k in keys])
        w = stats.wilcoxon(va, vb)
        arch[f"{BACKBONES[a]}_vs_{BACKBONES[b]}"] = {
            "mean_diff": float((va - vb).mean()),
            "wilcoxon_stat": float(w.statistic), "p_value": float(w.pvalue),
            "n_cells": len(keys)}
    out["architecture_wilcoxon"] = arch

    # ---- significant cell counts + multiple-comparison accounting ----
    sig = {}
    total_tests = total_sig = total_pos = total_neg = 0
    for s, name in BACKBONES.items():
        for state, tag in [("", "frozen"), ("_ft", "fine-tuned")]:
            d = load(f"diagnostics_{s}{state}", R)
            if not d:
                continue
            cells = [v["reps"]["pair"] for v in d["cells"].values()]
            n_sig = sum(c["significant"] for c in cells)
            n_pos = sum(c["significant"] and c["entanglement_cosine"] > 0 for c in cells)
            n_neg = sum(c["significant"] and c["entanglement_cosine"] < 0 for c in cells)
            sig[f"{name}_{tag}"] = {"significant": n_sig, "positive": n_pos,
                                    "negative": n_neg, "of": len(cells)}
            total_tests += len(cells); total_sig += n_sig
            total_pos += n_pos; total_neg += n_neg
    out["significant_cells"] = sig
    out["multiple_comparison"] = {
        "total_cell_tests": total_tests, "significant": total_sig,
        "positive": total_pos, "negative": total_neg,
        "expected_false_positives_at_0.05": round(0.05 * total_tests, 1)}

    # ---- transfer retention (diag 7,8) per backbone, fine-tuned ----
    transfer = {}
    for s, name in BACKBONES.items():
        d = ft_diag[s]
        if not d or "transfer" not in d:
            continue
        res = {}
        for kind, prefix in [("cross_model", "model@"), ("cross_strategy", "strategy@")]:
            self_v, cross_v = [], []
            for key, mat in d["transfer"].items():
                if key.startswith(prefix):
                    for pair, auc in mat.items():
                        x, y = pair.split("->")
                        (self_v if x == y else cross_v).append(auc)
            res[kind] = {"self_auroc": float(np.mean(self_v)),
                         "cross_auroc": float(np.mean(cross_v)),
                         "retention": float(np.mean(cross_v) / np.mean(self_v))}
        transfer[name] = res
    out["transfer"] = transfer

    # ---- SVD low-dimensionality (diag 9) ----
    svd = {}
    for s, name in BACKBONES.items():
        d = ft_diag[s]
        pc1 = [v["reps"]["pair"]["svd_explained_variance"][0] for v in d["cells"].values()]
        pc3 = [sum(v["reps"]["pair"]["svd_explained_variance"][:3]) for v in d["cells"].values()]
        svd[name] = {"pc1_mean": float(np.mean(pc1)), "top3_mean": float(np.mean(pc3))}
    out["svd"] = svd

    # ---- layer-probing depth trend (diag 1) ----
    probing = {}
    for s, name in BACKBONES.items():
        d = ft_diag[s]
        lv = {}
        for v in d["cells"].values():
            for l, a in v["probing"].items():
                lv.setdefault(l, []).append(a)
        probing[name] = {l: float(np.mean(lv[l]))
                         for l in sorted(lv, key=lambda z: int(z[1:]))}
    out["layer_probing"] = probing

    # ---- Cohen's d on fit-score delta (diag 6) ----
    cohens = {}
    for s, name in BACKBONES.items():
        d = ft_diag[s]
        ds = [v["reps"]["pair"]["fit_delta_mean"] / (v["reps"]["pair"]["fit_delta_std"] + 1e-9)
              for v in d["cells"].values()]
        cohens[name] = {"mean_cohens_d": float(np.mean(ds)),
                        "range": [float(np.min(ds)), float(np.max(ds))]}
    out["fit_delta_cohens_d"] = cohens

    # ---- circularity: labeler-attacker vs clean-attacker entanglement ----
    circ = {}
    for s, name in BACKBONES.items():
        d = ft_diag[s]
        byatt = {}
        for k, v in d["cells"].items():
            att = k.split("|")[1]
            byatt.setdefault(att, []).append(v["reps"]["pair"]["entanglement_cosine"])
        lab = [x for a in LABELER_ATTACKERS for x in byatt.get(a, [])]
        clean = [x for a in set(ATTACKERS) - LABELER_ATTACKERS for x in byatt.get(a, [])]
        clean_sig = sum(v["reps"]["pair"]["significant"] for k, v in d["cells"].items()
                        if k.split("|")[1] in (set(ATTACKERS) - LABELER_ATTACKERS))
        circ[name] = {
            "per_attacker": {a: float(np.mean(byatt[a])) for a in ATTACKERS},
            "labeler_attacker_mean": float(np.mean(lab)),
            "clean_attacker_mean": float(np.mean(clean)),
            "clean_attacker_significant_cells": clean_sig}
    out["circularity"] = circ

    (R / "analysis_stats.json").write_text(json.dumps(out, indent=2))
    # console summary
    print("== Q1 frozen vs fine-tuned (clean AUROC) ==")
    for n, v in fvf.items():
        print(f"  {n:11s} {v['frozen_auroc']:.3f} -> {v['finetuned_auroc']:.3f}  "
              f"(gain {v['gain']:+.3f})")
    print("== architecture entanglement (paired Wilcoxon) ==")
    for k, v in arch.items():
        print(f"  {k:25s} mean_diff {v['mean_diff']:+.3f}  p={v['p_value']:.4f}")
    print("== transfer retention (fine-tuned) ==")
    for n, v in transfer.items():
        print(f"  {n:11s} cross-model {v['cross_model']['retention']:.2f}  "
              f"cross-strategy {v['cross_strategy']['retention']:.2f}")
    print("== circularity ==")
    for n, v in circ.items():
        print(f"  {n:11s} labeler {v['labeler_attacker_mean']:+.3f} vs clean "
              f"{v['clean_attacker_mean']:+.3f}  (clean sig cells {v['clean_attacker_significant_cells']}/8)")
    print(f"\nwrote {R/'analysis_stats.json'}")


if __name__ == "__main__":
    main()
