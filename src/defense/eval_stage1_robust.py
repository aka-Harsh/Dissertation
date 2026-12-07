"""Stage 4 comparison row 1 — the undefended fine-tuned Stage-1 classifier
under attack, plus the randomized-smoothing baseline (comparison row 2).

For each (strategy, attacker) cell: classify original and manipulated resume
texts with the trained dual-encoder checkpoint and report robust accuracy and
attack success rate (gold-notfit predictions flipping to fit). Smoothing mode
adds majority-vote over k noisy copies of the text (random word deletion).

Run:  python -m src.defense.eval_stage1_robust --backbone bert-base-uncased
      python -m src.defense.eval_stage1_robust --backbone ... --smooth
Output: results/stage1_robust_{slug}[_smooth].json
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.utils import ensure_dirs, load_config, set_seed
from src.train.train_baseline import (DualEncoderClassifier, PairDataset,
                                      make_collate, slugify)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def word_dropout(text: str, p: float, rng: random.Random) -> str:
    words = text.split()
    kept = [w for w in words if rng.random() > p]
    return " ".join(kept) if len(kept) > 10 else text


@torch.no_grad()
def scores(model, tokenizer, collate, jd, resumes, batch_size):
    df = pd.DataFrame({"jd_text": jd, "resume_text": resumes,
                       "label": np.zeros(len(jd), dtype=np.float32)})
    loader = DataLoader(PairDataset(df, "label"), batch_size=batch_size,
                        collate_fn=collate)
    probs = []
    for jd_tok, res_tok, _ in loader:
        jd_tok = {k: v.to(DEVICE) for k, v in jd_tok.items()}
        res_tok = {k: v.to(DEVICE) for k, v in res_tok.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=DEVICE == "cuda"):
            logits = model(jd_tok, res_tok)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smooth", action="store_true",
                    help="randomized smoothing: majority vote over k noisy copies")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--noise", type=float, default=0.10)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    slug = slugify(args.backbone)

    ckpt = torch.load(Path(cfg["paths"]["checkpoints_dir"]) / slug / "best.pt",
                      map_location=DEVICE, weights_only=False)
    model = DualEncoderClassifier(args.backbone).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    thr = ckpt["threshold"]
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    collate = make_collate(tokenizer, args.backbone, cfg["training"]["max_length"])
    large = "large" in args.backbone.lower()
    bs = 8 if not large else 4

    def predict(jd, resumes):
        if not args.smooth:
            return scores(model, tokenizer, collate, jd, resumes, bs) >= thr
        votes = []
        for _ in range(args.k):
            noisy = [word_dropout(t, args.noise, rng) for t in resumes]
            votes.append(scores(model, tokenizer, collate, jd, noisy, bs) >= thr)
        return np.mean(votes, axis=0) >= 0.5

    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    out = {"backbone": args.backbone, "smooth": args.smooth,
           "threshold": float(thr), "cells": {}}
    for p in sorted(manip_dir.glob("*.parquet")):
        if p.name == "manip_subset.parquet":
            continue
        df = pd.read_parquet(p)
        if "excluded" in df.columns:
            df = df[~df.excluded]
        y = df.label_gold.astype(int).values
        pred_o = predict(df.jd_text.tolist(), df.resume_text_original.tolist())
        pred_m = predict(df.jd_text.tolist(), df.resume_text_manipulated.tolist())
        notfit = y == 0
        cell = {
            "n": int(len(df)),
            "orig_accuracy": float((pred_o == y).mean()),
            "robust_accuracy": float((pred_m == y).mean()),
            "attack_success_rate": float((~pred_o[notfit] & pred_m[notfit]).mean()),
            "flip_rate_any": float((pred_o != pred_m).mean()),
        }
        out["cells"][p.stem] = cell
        print(f"{p.stem:42s} robustAcc={cell['robust_accuracy']:.3f} "
              f"ASR={cell['attack_success_rate']:.3f}")

    out["mean_attack_success_rate"] = float(
        np.mean([c["attack_success_rate"] for c in out["cells"].values()]))
    suffix = "_smooth" if args.smooth else ""
    path = Path(cfg["paths"]["results_dir"]) / f"stage1_robust_{slug}{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"mean ASR: {out['mean_attack_success_rate']:.3f} -> {path}")


if __name__ == "__main__":
    main()
