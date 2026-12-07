"""STEP 6 — the diagnostic battery (task.md, decisions D8-D11).

Runs all 10 diagnostics from the embedding cache (no GPU forward passes):

  1  layer-wise probing (logreg 5-fold CV, AUROC per layer)
  2  Detector A - directional vector, 5-fold held-out scoring (D8)
  3  Detector B - Mahalanobis, fit on silver-train originals, PCA (D10)
  4  entanglement cosine = cos(fit_direction, manip_direction)   [headline]
  5  bootstrap 95% CI + permutation null for the cosine
  6  fit-score delta per resume (mean, std, frac > 0)
  7  cross-strategy direction transfer (AUROC matrix)
  8  cross-model direction transfer (AUROC matrix)
  9  SVD of shift vectors (explained variance)
 10  NN contamination (10-NN in silver train pool, silver-labeled fit fraction, D11)

Representations (D9): "resume" (resume-only embedding) and "pair"
([jd, resume, jd-resume]). BERTScore-excluded rows are dropped (D12) when the
`excluded` column exists (run bertscore_filter first for final numbers).

Run:  python -m src.diagnostics.run_diagnostics --backbone bert-base-uncased [--finetuned]
Output: results/diagnostics_{slug}.json
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.common.utils import ensure_dirs, load_config, set_seed
from src.diagnostics.extract_embeddings import PROBE_LAYERS
from src.train.train_baseline import slugify

RNG = np.random.default_rng(42)


def normalize(v, axis=-1):
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + 1e-12)


def load_npz(root: Path, name: str) -> dict:
    with np.load(root / f"{name}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def pair_rep(jd, res):
    return np.concatenate([jd, res, jd - res], axis=1)


class Cache:
    """Aligned embeddings for one backbone/weights-state."""

    def __init__(self, cfg, slug):
        self.root = Path(cfg["paths"]["embeddings_dir"]) / slug
        self.gold = load_npz(self.root, "gold")
        self.silver = load_npz(self.root, "silver_train")
        self.orig = load_npz(self.root, "manip_originals")
        self.orig_idx = {p: i for i, p in enumerate(self.orig["pair_id"])}

        gold_dir = Path(cfg["paths"]["gold_dir"])
        gold_df = pd.concat([pd.read_parquet(p)
                             for p in sorted(gold_dir.glob("gold_*.parquet"))],
                            ignore_index=True)
        gold_lab = gold_df.set_index("pair_id")["label_gold"].astype(int)
        self.gold_y = gold_lab.reindex(self.gold["pair_id"]).values

        silver_df = pd.read_parquet(Path(cfg["paths"]["silver_dir"]) / "silver_pool.parquet")
        s_lab = silver_df.set_index("pair_id")["label_silver"].astype(int)
        self.silver_y = s_lab.reindex(self.silver["pair_id"]).values

        self.manip_dir = Path(cfg["paths"]["manipulated_dir"])
        self.cells = {}  # (strategy, attacker_slug) -> dict
        for p in sorted(self.manip_dir.glob("*.parquet")):
            if p.name == "manip_subset.parquet":
                continue
            strat, attacker = p.stem.rsplit("_", 1)
            df = pd.read_parquet(p)
            emb = load_npz(self.root, f"manip_{p.stem}")
            keep = ~df["excluded"].values if "excluded" in df.columns \
                else np.ones(len(df), bool)
            ids = df["pair_id"].values[keep]
            rows = np.array([self.orig_idx[i] for i in ids])
            self.cells[(strat, attacker)] = {
                "ids": ids,
                "orig_res": self.orig["resume_final"][rows].astype(np.float32),
                "orig_jd": self.orig["jd_final"][rows].astype(np.float32),
                "manip_res": emb["resume_final"][keep].astype(np.float32),
                "orig_layers": {l: self.orig[f"resume_L{l}"][rows].astype(np.float32)
                                for l in self.layers},
                "manip_layers": {l: emb[f"resume_L{l}"][keep].astype(np.float32)
                                 for l in self.layers},
            }

    @property
    def layers(self):
        return [int(k.split("L")[1]) for k in self.orig if k.startswith("resume_L")]

    def reps(self, cell):
        """(orig_X, manip_X) per representation. Manipulated pairs share the
        original JD, so the pair rep uses orig_jd on both sides."""
        return {
            "resume": (cell["orig_res"], cell["manip_res"]),
            "pair": (pair_rep(cell["orig_jd"], cell["orig_res"]),
                     pair_rep(cell["orig_jd"], cell["manip_res"])),
        }

    def gold_rep(self, rep):
        res = self.gold["resume_final"].astype(np.float32)
        if rep == "resume":
            return res
        return pair_rep(self.gold["jd_final"].astype(np.float32), res)

    def silver_rep(self, rep):
        res = self.silver["resume_final"].astype(np.float32)
        if rep == "resume":
            return res
        return pair_rep(self.silver["jd_final"].astype(np.float32), res)


# ---------- diagnostics ----------

def probe_layers(cell) -> dict:
    """(1) logistic-regression probe per layer, 5-fold CV AUROC."""
    out = {}
    for l, orig in cell["orig_layers"].items():
        X = np.vstack([orig, cell["manip_layers"][l]])
        y = np.r_[np.zeros(len(orig)), np.ones(len(cell["manip_layers"][l]))]
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
            clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.decision_function(X[te])))
        out[f"L{l}"] = float(np.mean(aucs))
    return out


def direction(orig, manip):
    return normalize(manip.mean(0) - orig.mean(0))


def detector_a(orig, manip) -> float:
    """(2) held-out directional detector (D8): direction from 4/5, score 1/5."""
    n = len(orig)
    idx = RNG.permutation(n)
    folds = np.array_split(idx, 5)
    aucs = []
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        d = direction(orig[tr], manip[tr])
        scores = np.r_[normalize(orig[te]) @ d, normalize(manip[te]) @ d]
        y = np.r_[np.zeros(len(te)), np.ones(len(te))]
        aucs.append(roc_auc_score(y, scores))
    return float(np.mean(aucs))


def detector_b(silver_X, orig, manip, n_comp=128) -> float:
    """(3) Mahalanobis fit on silver-train originals with PCA (D10)."""
    pca = PCA(n_components=min(n_comp, silver_X.shape[1], len(silver_X) - 1),
              random_state=42).fit(silver_X)
    Z = pca.transform(silver_X)
    mu, cov = Z.mean(0), np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])
    inv = np.linalg.inv(cov)

    def maha(X):
        D = pca.transform(X) - mu
        return np.sqrt(np.einsum("ij,jk,ik->i", D, inv, D))

    scores = np.r_[maha(orig), maha(manip)]
    y = np.r_[np.zeros(len(orig)), np.ones(len(manip))]
    return float(roc_auc_score(y, scores))


def entanglement(gold_X, gold_y, orig, manip, n_boot=1000) -> dict:
    """(4)+(5)+(6) entanglement cosine, bootstrap CI, permutation null,
    fit-score delta."""
    fit_dir = normalize(gold_X[gold_y == 1].mean(0) - gold_X[gold_y == 0].mean(0))
    manip_dir = direction(orig, manip)
    cos = float(fit_dir @ manip_dir)

    boots = []
    fit_idx, not_idx = np.where(gold_y == 1)[0], np.where(gold_y == 0)[0]
    n = len(orig)
    for _ in range(n_boot):
        f = normalize(gold_X[RNG.choice(fit_idx, len(fit_idx))].mean(0)
                      - gold_X[RNG.choice(not_idx, len(not_idx))].mean(0))
        m_idx = RNG.choice(n, n)
        m = direction(orig[m_idx], manip[m_idx])
        boots.append(f @ m)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    dim = gold_X.shape[1]
    null = normalize(RNG.standard_normal((n_boot, dim))) @ fit_dir
    null_hi = float(np.percentile(np.abs(null), 97.5))

    deltas = (manip - orig) @ fit_dir
    return {
        "entanglement_cosine": cos,
        "ci95": [float(lo), float(hi)],
        "null_95_abs": null_hi,
        "significant": bool(abs(cos) > null_hi and (lo > 0 or hi < 0)),
        "fit_delta_mean": float(deltas.mean()),
        "fit_delta_std": float(deltas.std()),
        "fit_delta_frac_positive": float((deltas > 0).mean()),
    }


def transfer_auc(src_orig, src_manip, dst_orig, dst_manip) -> float:
    """(7)+(8) direction from source cell, scored on destination cell."""
    d = direction(src_orig, src_manip)
    scores = np.r_[normalize(dst_orig) @ d, normalize(dst_manip) @ d]
    y = np.r_[np.zeros(len(dst_orig)), np.ones(len(dst_manip))]
    return float(roc_auc_score(y, scores))


def svd_variance(orig, manip, k=10) -> list:
    """(9) explained variance of the shift-vector subspace."""
    shifts = manip - orig
    shifts = shifts - shifts.mean(0)
    s = np.linalg.svd(shifts, compute_uv=False)
    ev = (s ** 2) / (s ** 2).sum()
    return [float(x) for x in ev[:k]]


def nn_contamination(silver_X, silver_y, orig, manip, k=10) -> dict:
    """(10) fraction of silver-fit neighbours around manip vs orig resumes."""
    pool = normalize(silver_X)

    def frac_fit(X):
        sims = normalize(X) @ pool.T
        nn = np.argsort(-sims, axis=1)[:, :k]
        return silver_y[nn].mean(axis=1)

    fo, fm = frac_fit(orig), frac_fit(manip)
    return {
        "orig_fit_frac": float(fo.mean()),
        "manip_fit_frac": float(fm.mean()),
        "delta": float((fm - fo).mean()),
        "frac_resumes_moved_toward_fit": float((fm > fo).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--finetuned", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--suffix", default="",
                    help="slug suffix (e.g. __seed1) for a multi-seed embedding set")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    slug = slugify(args.backbone) + args.suffix + ("_ft" if args.finetuned else "")
    cache = Cache(cfg, slug)
    print(f"{slug}: {len(cache.cells)} cells, layers {cache.layers}")

    results = {"backbone": args.backbone, "finetuned": args.finetuned, "cells": {},
               "transfer": {}}

    for (strat, attacker), cell in cache.cells.items():
        key = f"{strat}|{attacker}"
        results["cells"][key] = {"n": int(len(cell["ids"])),
                                 "probing": probe_layers(cell), "reps": {}}
        for rep, (orig, manip) in cache.reps(cell).items():
            gold_X = cache.gold_rep(rep)
            r = {
                "detector_a_auroc": detector_a(orig, manip),
                "detector_b_auroc": detector_b(cache.silver_rep(rep), orig, manip),
                **entanglement(gold_X, cache.gold_y, orig, manip, args.n_boot),
                "svd_explained_variance": svd_variance(orig, manip),
                "nn_contamination": nn_contamination(
                    cache.silver_rep(rep), cache.silver_y, orig, manip),
            }
            results["cells"][key]["reps"][rep] = r
        e = results["cells"][key]["reps"]["pair"]
        print(f"{key:40s} A={e['detector_a_auroc']:.3f} "
              f"B={e['detector_b_auroc']:.3f} "
              f"cos={e['entanglement_cosine']:+.3f} "
              f"[{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}] "
              f"dFit={e['fit_delta_frac_positive']:.2f}")

    # transfer matrices in the pair representation
    strategies = sorted({s for s, _ in cache.cells})
    attackers = sorted({a for _, a in cache.cells})
    def cell_reps(s, a):
        return cache.reps(cache.cells[(s, a)])["pair"]
    for a in attackers:  # cross-strategy, per attacker
        mat = {}
        for s1, s2 in product(strategies, strategies):
            if (s1, a) in cache.cells and (s2, a) in cache.cells:
                mat[f"{s1}->{s2}"] = transfer_auc(*cell_reps(s1, a), *cell_reps(s2, a))
        results["transfer"][f"strategy@{a}"] = mat
    for s in strategies:  # cross-model, per strategy
        mat = {}
        for a1, a2 in product(attackers, attackers):
            if (s, a1) in cache.cells and (s, a2) in cache.cells:
                mat[f"{a1}->{a2}"] = transfer_auc(*cell_reps(s, a1), *cell_reps(s, a2))
        results["transfer"][f"model@{s}"] = mat

    out = Path(cfg["paths"]["results_dir"]) / f"diagnostics_{slug}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
