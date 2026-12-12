"""Mechanism study: WHY are retrieval-tuned encoders prone to entanglement?

Measures the standard contrastive-geometry properties of each encoder's FROZEN embedding
space (the pretraining geometry, before task fine-tuning) and lines them up against the
entanglement cosine, to see which property tracks entanglement across encoders.

Metrics (on L2-normalised résumé embeddings f; Wang & Isola 2020):
  anisotropy  = mean_{i≠j} cos(f_i, f_j)                 (cone effect; high = narrow cone)
  uniformity  = log E_{i≠j} exp(-2 ||f_i - f_j||^2)      (lower = more uniformly spread)
  alignment   = E_{(orig,manip)} ||f_orig - f_manip||^2  (lower = manip maps close to orig)

Then reports these alongside frozen & fine-tuned entanglement (mean cell cosine).
Writes results/mechanism.json.
"""
import glob
import json
from pathlib import Path

import numpy as np

from src.common.utils import load_config
from src.diagnostics.run_diagnostics import load_npz, normalize
from src.figures import style as S

ENCODERS = [
    ("bert-base-uncased", "BERT", "masked-LM"),
    ("microsoft/deberta-v3-base", "DeBERTa", "replaced-token"),
    ("intfloat/e5-large-v2", "E5-large", "contrastive/retrieval"),
    ("BAAI/bge-base-en-v1.5", "bge-base", "contrastive/retrieval"),
]
RNG = np.random.default_rng(0)


def slugify(name):
    return name.split("/")[-1].replace(".", "-")


def anisotropy(F, n=20000):
    i = RNG.integers(0, len(F), n); j = RNG.integers(0, len(F), n)
    m = i != j
    return float((F[i[m]] * F[j[m]]).sum(1).mean())


def uniformity(F, n=20000, t=2.0):
    i = RNG.integers(0, len(F), n); j = RNG.integers(0, len(F), n)
    m = i != j
    d2 = ((F[i[m]] - F[j[m]]) ** 2).sum(1)           # squared L2 distance
    return float(np.log(np.mean(np.exp(-t * d2))))


def alignment(Fa, Fb):
    return float(((Fa - Fb) ** 2).sum(1).mean())     # over matched (orig, manip) pairs


def mean_entanglement(slug, ft):
    tag = f"diagnostics_{slug}" + ("_ft" if ft else "")
    d = S.load_json(tag)
    if not d:
        return None
    return float(np.mean([c["reps"]["pair"]["entanglement_cosine"]
                          for c in d["cells"].values()]))


def main():
    cfg = load_config()
    emb_dir = Path(cfg["paths"]["embeddings_dir"])
    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    rows = {}
    for name, short, obj in ENCODERS:
        slug = slugify(name)
        root = emb_dir / slug                          # FROZEN embeddings
        if not (root / "gold.npz").exists():
            print(f"skip {short} (no frozen embeddings yet)")
            continue
        gold = load_npz(root, "gold")
        F = normalize(gold["resume_final"].astype(np.float64))

        # alignment on clean-strategy (fact-preserving) (orig, manip) pairs
        orig = load_npz(root, "manip_originals")
        oidx = {p: i for i, p in enumerate(orig["pair_id"])}
        aligns = []
        for p in sorted(manip_dir.glob("professional_rewrite_*.parquet")) + \
                 sorted(manip_dir.glob("structural_reorganize_*.parquet")):
            stem = p.stem
            f = root / f"manip_{stem}.npz"
            if not f.exists():
                continue
            import pandas as pd
            df = pd.read_parquet(p)
            keep = ~df["excluded"].values if "excluded" in df.columns else np.ones(len(df), bool)
            ids = df["pair_id"].values[keep]
            rows_o = np.array([oidx[i] for i in ids])
            Fo = normalize(orig["resume_final"][rows_o].astype(np.float64))
            Fm = normalize(load_npz(root, f"manip_{stem}")["resume_final"][keep].astype(np.float64))
            aligns.append(alignment(Fo, Fm))

        rows[short] = {
            "objective": obj,
            "anisotropy": anisotropy(F),
            "uniformity": uniformity(F),
            "alignment": float(np.mean(aligns)) if aligns else None,
            "entanglement_frozen": mean_entanglement(slug, ft=False),
            "entanglement_ft": mean_entanglement(slug, ft=True),
        }

    (Path(cfg["paths"]["results_dir"]) / "mechanism.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{'encoder':10s} {'objective':22s} {'anisotropy':>11s} {'uniformity':>11s} "
          f"{'alignment':>10s} {'ent(froz)':>10s} {'ent(ft)':>9s}")
    for short, r in rows.items():
        a = f"{r['alignment']:.3f}" if r['alignment'] is not None else "   n/a"
        ef = f"{r['entanglement_frozen']:+.3f}" if r['entanglement_frozen'] is not None else "  n/a"
        et = f"{r['entanglement_ft']:+.3f}" if r['entanglement_ft'] is not None else "  n/a"
        print(f"{short:10s} {r['objective']:22s} {r['anisotropy']:>11.3f} {r['uniformity']:>11.3f} "
              f"{a:>10s} {ef:>10s} {et:>9s}")

    # correlations across encoders (few points — report Spearman as a trend)
    have = [r for r in rows.values() if r["entanglement_ft"] is not None]
    if len(have) >= 3:
        from scipy.stats import spearmanr
        ent = [r["entanglement_ft"] for r in have]
        print(f"\nSpearman vs entanglement_ft across {len(have)} encoders (trend only):")
        for metric in ["anisotropy", "uniformity", "alignment"]:
            vals = [r[metric] for r in have]
            if all(v is not None for v in vals):
                rho, _ = spearmanr(vals, ent)
                print(f"  {metric:11s} rho = {rho:+.2f}")


if __name__ == "__main__":
    main()
