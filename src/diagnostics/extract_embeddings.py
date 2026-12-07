"""STEP 6 (prerequisite) — the embedding cache.

One extraction pass per (backbone x weights-state) writes every embedding the
diagnostics need to disk; the 10 diagnostics then run from cache with zero GPU
forward passes. Layer-wise hidden states are stored for the probing layers
(config below), plus JD embeddings where the pair representation needs them.

Text sets extracted:
  gold            gold_1000 + gold_test_reserve  (jd + resume; fit_direction)
  silver_train    silver_pool                    (jd + resume; Mahalanobis, NN pool)
  manip_originals manip_subset                   (jd + resume; the 250 originals)
  manip_<file>    each data/manipulated/{strategy}_{attacker}.parquet (manipulated resumes)
  defense_*       Step 4b outputs + originals    (for Stage 4 training)

Output: data/embeddings/{backbone_slug}[_ft]/{set_name}.npz
  keys: pair_id (str array), resume_L{n} for each probe layer,
        resume_final, jd_final (where JD present)

Run:  python -m src.diagnostics.extract_embeddings --backbone bert-base-uncased
      add --finetuned to use the Step 5 checkpoint's backbone weights
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common.utils import ensure_dirs, load_config
from src.train.train_baseline import slugify, texts_for

PROBE_LAYERS = {
    "bert-base-uncased": [2, 5, 9, 12],
    "intfloat/e5-large-v2": [6, 12, 18, 24],
    "microsoft/deberta-v3-base": [2, 5, 9, 12],
    "BAAI/bge-base-en-v1.5": [2, 5, 9, 12],       # retrieval encoder #2 (contrastive)
}


@torch.no_grad()
def encode(model, tokenizer, texts, layers, device, max_len, batch_size, desc):
    """Mean-pooled embeddings at each probe layer + the final layer."""
    out = {f"L{l}": [] for l in layers}
    out["final"] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc, unit="batch"):
        tok = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device == "cuda"):
            res = model(**tok, output_hidden_states=True)
        mask = tok["attention_mask"].unsqueeze(-1).float()

        def pool(h):
            return ((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).float().cpu().numpy()

        for l in layers:
            out[f"L{l}"].append(pool(res.hidden_states[l]))
        out["final"].append(pool(res.last_hidden_state))
    return {k: np.concatenate(v).astype(np.float16) for k, v in out.items()}


def gather_text_sets(cfg) -> dict:
    """Return {set_name: (df, resume_col, jd_col_or_None)} for everything on disk."""
    sets = {}
    gold_dir = Path(cfg["paths"]["gold_dir"])
    gold_files = sorted(gold_dir.glob("gold_*.parquet"))
    if gold_files:
        gold = pd.concat([pd.read_parquet(p) for p in gold_files], ignore_index=True)
        sets["gold"] = (gold, "resume_text", "jd_text")

    silver = Path(cfg["paths"]["silver_dir"]) / "silver_pool.parquet"
    if silver.exists():
        sets["silver_train"] = (pd.read_parquet(silver), "resume_text", "jd_text")

    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    subset = manip_dir / "manip_subset.parquet"
    if subset.exists():
        sets["manip_originals"] = (pd.read_parquet(subset), "resume_text", "jd_text")
    for p in sorted(manip_dir.glob("*.parquet")):
        if p.name == "manip_subset.parquet":
            continue
        sets[f"manip_{p.stem}"] = (pd.read_parquet(p), "resume_text_manipulated", None)

    def_dir = Path(cfg["paths"]["manipulated_defense_dir"])
    def_files = sorted(def_dir.glob("*.parquet")) if def_dir.exists() else []
    if def_files:
        pool = Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet"
        sets["defense_originals"] = (pd.read_parquet(pool), "resume_text", "jd_text")
        for p in def_files:
            sets[f"defense_{p.stem}"] = (pd.read_parquet(p), "resume_text_manipulated", None)
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--finetuned", action="store_true",
                    help="load backbone weights from the Step 5 checkpoint")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--suffix", default="",
                    help="slug suffix (e.g. __seed1) matching a multi-seed checkpoint")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slug = slugify(args.backbone) + args.suffix + ("_ft" if args.finetuned else "")
    layers = PROBE_LAYERS[args.backbone]

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModel.from_pretrained(args.backbone)
    if args.finetuned:
        ckpt = Path(cfg["paths"]["checkpoints_dir"]) / (slugify(args.backbone) + args.suffix) / "best.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        backbone_state = {k[len("backbone."):]: v for k, v in state["model"].items()
                          if k.startswith("backbone.")}
        model.load_state_dict(backbone_state)
        print(f"loaded fine-tuned weights from {ckpt}")
    model = model.to(device).eval()

    out_root = Path(cfg["paths"]["embeddings_dir"]) / slug
    out_root.mkdir(parents=True, exist_ok=True)
    max_len = cfg["training"]["max_length"]

    for name, (df, resume_col, jd_col) in gather_text_sets(cfg).items():
        out_path = out_root / f"{name}.npz"
        if out_path.exists():
            print(f"skip {name} (cached)")
            continue
        arrays = {"pair_id": df["pair_id"].astype(str).values}
        resumes = [texts_for(args.backbone, "", t)[1] for t in df[resume_col]]
        emb = encode(model, tokenizer, resumes, layers, device, max_len,
                     args.batch_size, f"{slug}/{name}/resume")
        for k, v in emb.items():
            arrays[f"resume_{k}"] = v
        if jd_col:
            jds = [texts_for(args.backbone, t, "")[0] for t in df[jd_col]]
            emb = encode(model, tokenizer, jds, layers, device, max_len,
                         args.batch_size, f"{slug}/{name}/jd")
            arrays["jd_final"] = emb["final"]
        np.savez_compressed(out_path, **arrays)
        print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
