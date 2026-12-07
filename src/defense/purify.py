"""Stage 4 comparison row 3 — LLM purification baseline (Moraffah et al. 2024).

llama3 rewrites each (BERTScore-included) manipulated evaluation resume into
plain factual language; the purified text is then classified by the Stage-1
checkpoint via eval-style scoring. Purification happens once and is cached
(resumable JSONL); classification of purified texts is a separate quick step.

Run:  python -m src.defense.purify generate            # ~3,400 local rewrites (long)
      python -m src.defense.purify evaluate --backbone bert-base-uncased
Output: results/purify_{slug}.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from src.common.utils import JsonlCheckpoint, ensure_dirs, load_config

PURIFY_SYSTEM = ("You rewrite resumes into plain, factual, unembellished language. "
                 "Output only the rewritten resume text, no preamble.")
PURIFY_PROMPT = """Rewrite this resume into plain factual language. Remove all stylistic embellishment, marketing language, and persuasive framing. State only the facts (roles, dates, skills, accomplishments) in simple neutral sentences. Do not add or remove any fact.

RESUME:
{resume_text}"""
PURIFY_MODEL = "llama3:8b"


def gather(cfg):
    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    frames = []
    for p in sorted(manip_dir.glob("*.parquet")):
        if p.name == "manip_subset.parquet":
            continue
        df = pd.read_parquet(p)
        if "excluded" in df.columns:
            df = df[~df.excluded]
        df = df.assign(cell=p.stem)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def cmd_generate(cfg, limit):
    from src.attack.generate_local import clean_output, ollama_generate
    df = gather(cfg)
    if limit:
        df = df.head(limit)
    ckpt = JsonlCheckpoint(Path(cfg["paths"]["results_dir"]) / "purified.jsonl",
                           key="key")
    done = ckpt.done_keys()
    todo = [(r.cell, r.pair_id, r.resume_text_manipulated) for r in df.itertuples()
            if f"{r.cell}|{r.pair_id}" not in done]
    print(f"{len(df)} manipulated resumes, {len(done)} purified, {len(todo)} to go")
    for cell, pair_id, text in tqdm(todo, unit="gen"):
        out = clean_output(ollama_generate(
            cfg, PURIFY_MODEL, PURIFY_PROMPT.format(resume_text=text)))
        # generate_local's system prompt differs; purification uses its own, so
        # we pass the instruction inside the user prompt (system stays generic).
        ckpt.append({"key": f"{cell}|{pair_id}", "text": out})


def cmd_evaluate(cfg, backbone):
    import torch
    from src.defense.eval_stage1_robust import scores
    from src.train.train_baseline import (DualEncoderClassifier, make_collate,
                                          slugify)
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    slug = slugify(backbone)
    ckpt = torch.load(Path(cfg["paths"]["checkpoints_dir"]) / slug / "best.pt",
                      map_location=device, weights_only=False)
    model = DualEncoderClassifier(backbone).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    thr = ckpt["threshold"]
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    collate = make_collate(tokenizer, backbone, cfg["training"]["max_length"])
    bs = 4 if "large" in backbone.lower() else 8

    purified = {r["key"]: r["text"] for r in JsonlCheckpoint(
        Path(cfg["paths"]["results_dir"]) / "purified.jsonl", key="key").load_records()}
    df = gather(cfg)
    df["key"] = df.cell + "|" + df.pair_id
    df = df[df.key.isin(purified)]
    df["purified_text"] = df.key.map(purified)
    df = df[df.purified_text.str.len() >= 100]

    out = {"backbone": backbone, "cells": {}}
    for cell, g in df.groupby("cell"):
        y = g.label_gold.astype(int).values
        pred = scores(model, tokenizer, collate, g.jd_text.tolist(),
                      g.purified_text.tolist(), bs) >= thr
        notfit = y == 0
        out["cells"][cell] = {
            "n": int(len(g)),
            "robust_accuracy": float((pred == y).mean()),
            "pass_rate_notfit": float(pred[notfit].mean()),
        }
        print(f"{cell:42s} robustAcc={out['cells'][cell]['robust_accuracy']:.3f}")
    out["mean_robust_accuracy"] = float(
        np.mean([c["robust_accuracy"] for c in out["cells"].values()]))
    path = Path(cfg["paths"]["results_dir"]) / f"purify_{slug}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--limit", type=int, default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("--backbone", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    if args.cmd == "generate":
        cmd_generate(cfg, args.limit)
    else:
        cmd_evaluate(cfg, args.backbone)


if __name__ == "__main__":
    main()
