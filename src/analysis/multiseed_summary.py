"""Aggregate multi-seed diagnostics into training-randomness error bars.

Reads results/diagnostics_{slug}__seed{N}_ft.json for every backbone x seed produced
by scripts/multiseed.sh, and reports, per backbone: mean +/- std of the mean
entanglement cosine and of the significant-cell count across seeds. Also checks the
headline ordering (E5 > BERT and E5 > DeBERTa in mean entanglement) holds in EVERY
seed -- i.e. "E5 stands apart" is not a lucky-seed artifact.

Writes results/multiseed_summary.json.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

from src.common.utils import load_config
from src.train.train_baseline import slugify

BACKBONES = ["bert-base-uncased", "microsoft/deberta-v3-base", "intfloat/e5-large-v2"]


def cell_entanglements(diag):
    return [c["reps"]["pair"]["entanglement_cosine"] for c in diag["cells"].values()]


def cell_sig(diag):
    return sum(bool(c["reps"]["pair"]["significant"]) for c in diag["cells"].values())


def main():
    cfg = load_config()
    R = Path(cfg["paths"]["results_dir"])
    per_bb = {}
    for bb in BACKBONES:
        slug = slugify(bb)
        files = sorted(glob.glob(str(R / f"diagnostics_{slug}__seed*_ft.json")))
        seeds = {}
        for f in files:
            s = int(re.search(r"__seed(\d+)_ft", f).group(1))
            d = json.load(open(f))
            seeds[s] = {"mean_cos": float(np.mean(cell_entanglements(d))),
                        "sig_cells": cell_sig(d)}
        # include the canonical (default-seed) run if present, labelled seed 0
        canon = R / f"diagnostics_{slug}_ft.json"
        if canon.exists():
            d = json.load(open(canon))
            seeds[0] = {"mean_cos": float(np.mean(cell_entanglements(d))),
                        "sig_cells": cell_sig(d), "note": "canonical/default-seed run"}
        if not seeds:
            continue
        coss = [v["mean_cos"] for v in seeds.values()]
        sigs = [v["sig_cells"] for v in seeds.values()]
        per_bb[slug] = {
            "n_seeds": len(seeds),
            "mean_cos_mean": float(np.mean(coss)), "mean_cos_std": float(np.std(coss, ddof=1) if len(coss) > 1 else 0.0),
            "sig_cells_mean": float(np.mean(sigs)), "sig_cells_std": float(np.std(sigs, ddof=1) if len(sigs) > 1 else 0.0),
            "per_seed": seeds,
        }

    # headline ordering per seed: does E5 lead BERT and DeBERTa in every shared seed?
    e5, bert, deb = slugify(BACKBONES[2]), slugify(BACKBONES[0]), slugify(BACKBONES[1])
    ordering = {}
    if all(k in per_bb for k in (e5, bert, deb)):
        shared = set(per_bb[e5]["per_seed"]) & set(per_bb[bert]["per_seed"]) & set(per_bb[deb]["per_seed"])
        wins = {s: (per_bb[e5]["per_seed"][s]["mean_cos"] > per_bb[bert]["per_seed"][s]["mean_cos"]
                    and per_bb[e5]["per_seed"][s]["mean_cos"] > per_bb[deb]["per_seed"][s]["mean_cos"])
                for s in sorted(shared)}
        ordering = {"seeds_checked": sorted(shared),
                    "e5_leads_in_every_seed": bool(all(wins.values())),
                    "per_seed_e5_leads": wins}

    out = {"per_backbone": per_bb, "headline_ordering": ordering}
    (R / "multiseed_summary.json").write_text(json.dumps(out, indent=2))
    print("=== multi-seed entanglement (mean cos +/- std across seeds) ===")
    for slug, v in per_bb.items():
        print(f"{slug:26s} cos {v['mean_cos_mean']:+.3f} +/- {v['mean_cos_std']:.3f} | "
              f"sig {v['sig_cells_mean']:.1f} +/- {v['sig_cells_std']:.1f}  (n={v['n_seeds']})")
    if ordering:
        print(f"E5 leads BERT & DeBERTa in every seed: {ordering['e5_leads_in_every_seed']} "
              f"({len(ordering['seeds_checked'])} seeds)")
    print(f"-> {R/'multiseed_summary.json'}")


if __name__ == "__main__":
    main()
