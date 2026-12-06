"""STEP 5 — Stage 1 baseline classifiers (DualEncoderClassifier).

Architecture (task.md): backbone encodes JD and resume separately -> mean-pool
-> concat [jd, resume, jd - resume] -> MLP head -> BCEWithLogits. Trained on
silver_pool (label_silver), early stopping on val_pairs F1, evaluated on the
gold sets (headline) and silver_eval (secondary).

Class imbalance (~12% fit) is handled with pos_weight = n_neg/n_pos, and the
decision threshold is tuned on val F1 rather than fixed at 0.5.

Sized for a 6 GB RTX 4050: fp16 autocast, gradient accumulation, and gradient
checkpointing (auto-enabled for large backbones).

Run (one backbone at a time; the GPU fits one training run):
  python -m src.train.train_baseline --backbone bert-base-uncased
  python -m src.train.train_baseline --backbone microsoft/deberta-v3-base
  python -m src.train.train_baseline --backbone intfloat/e5-large-v2
  add --smoke for a 200-pair, 1-epoch pipeline test
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common.utils import ensure_dirs, load_config, set_seed


def slugify(name: str) -> str:
    return name.split("/")[-1].replace(".", "-")


def texts_for(backbone: str, jd: str, resume: str) -> tuple[str, str]:
    # e5 models require instruction prefixes to match their pretraining
    if "e5" in backbone.lower():
        return "query: " + jd, "passage: " + resume
    return jd, resume


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_col: str):
        self.jd = df["jd_text"].tolist()
        self.resume = df["resume_text"].tolist()
        self.y = df[label_col].astype(np.float32).values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.jd[i], self.resume[i], self.y[i]


def make_collate(tokenizer, backbone: str, max_len: int):
    def collate(batch):
        jds, resumes, ys = zip(*batch)
        jds, resumes = zip(*[texts_for(backbone, j, r) for j, r in zip(jds, resumes)])
        tok = lambda texts: tokenizer(list(texts), padding=True, truncation=True,
                                      max_length=max_len, return_tensors="pt")
        return tok(jds), tok(resumes), torch.tensor(ys)
    return collate


class DualEncoderClassifier(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        # force fp32 master weights: some hub configs load fp16, which breaks
        # the AMP GradScaler ("Attempting to unscale FP16 gradients")
        self.backbone = AutoModel.from_pretrained(backbone_name,
                                                  torch_dtype=torch.float32)
        dim = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(dim * 3, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    @staticmethod
    def mean_pool(out, mask):
        h = out.last_hidden_state
        mask = mask.unsqueeze(-1).float()
        return (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def encode(self, tok):
        out = self.backbone(**tok)
        return self.mean_pool(out, tok["attention_mask"])

    def forward(self, jd_tok, res_tok):
        jd = self.encode(jd_tok)
        res = self.encode(res_tok)
        feats = torch.cat([jd, res, jd - res], dim=-1)
        return self.head(feats).squeeze(-1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for jd_tok, res_tok, y in loader:
        jd_tok = {k: v.to(device) for k, v in jd_tok.items()}
        res_tok = {k: v.to(device) for k, v in res_tok.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device == "cuda"):
            logits = model(jd_tok, res_tok)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def metrics_at(probs, ys, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(ys, probs)),
        "f1": float(f1_score(ys, preds, zero_division=0)),
        "precision": float(precision_score(ys, preds, zero_division=0)),
        "recall": float(recall_score(ys, preds, zero_division=0)),
        "accuracy": float(accuracy_score(ys, preds)),
        "threshold": float(threshold),
        "n": int(len(ys)),
        "positive_rate": float(ys.mean()),
    }


def best_f1_threshold(probs, ys):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(ys, (probs >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="override cfg seed (for multi-seed runs)")
    ap.add_argument("--suffix", default="",
                    help="append to the slug for checkpoint/results paths "
                         "(e.g. __seed1) so multi-seed runs do not clobber the canonical one")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(args.seed if args.seed is not None else cfg["seed"])
    t = cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    slug = slugify(args.backbone) + args.suffix
    print(f"Backbone {args.backbone} on {device}")

    silver_dir = Path(cfg["paths"]["silver_dir"])
    train_df = pd.read_parquet(silver_dir / "silver_pool.parquet")
    val_df = pd.read_parquet(silver_dir / "val_pairs.parquet")
    if args.smoke:
        train_df, val_df = train_df.head(200), val_df.head(100)

    large = "large" in args.backbone.lower()
    batch_size = 2 if large else t["batch_size"]
    grad_accum = t["grad_accum"] * (t["batch_size"] // batch_size)
    n_pos = int((train_df.label_silver == 1).sum())
    n_neg = len(train_df) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device)
    print(f"train {len(train_df)} ({n_pos} pos) | val {len(val_df)} | "
          f"batch {batch_size} x accum {grad_accum} | pos_weight {pos_weight.item():.1f}")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    collate = make_collate(tokenizer, args.backbone, t["max_length"])
    train_loader = DataLoader(PairDataset(train_df, "label_silver"),
                              batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(PairDataset(val_df, "label_silver"),
                            batch_size=batch_size * 2, collate_fn=collate)

    model = DualEncoderClassifier(args.backbone).to(device)
    if large:
        model.backbone.gradient_checkpointing_enable()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": float(t["encoder_lr"])},
        {"params": model.head.parameters(), "lr": float(t["head_lr"])},
    ])
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and t["fp16"])

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / slug
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1, patience_left = -1.0, t["early_stop_patience"]
    max_epochs = 1 if args.smoke else t["max_epochs"]

    for epoch in range(1, max_epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        optim.zero_grad()
        for step, (jd_tok, res_tok, y) in enumerate(
                tqdm(train_loader, desc=f"epoch {epoch}", unit="batch")):
            jd_tok = {k: v.to(device) for k, v in jd_tok.items()}
            res_tok = {k: v.to(device) for k, v in res_tok.items()}
            y = y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=device == "cuda" and t["fp16"]):
                loss = loss_fn(model(jd_tok, res_tok), y) / grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * grad_accum
            if (step + 1) % grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()

        probs, ys = predict(model, val_loader, device)
        thr = best_f1_threshold(probs, ys)
        val = metrics_at(probs, ys, thr)
        print(f"epoch {epoch}: loss {running/len(train_loader):.4f} | "
              f"val F1 {val['f1']:.3f} AUROC {val['auroc']:.3f} thr {thr:.2f} | "
              f"{(time.time()-t0)/60:.1f} min")

        if val["f1"] > best_f1:
            best_f1, patience_left = val["f1"], t["early_stop_patience"]
            torch.save({"model": model.state_dict(), "backbone": args.backbone,
                        "threshold": thr, "val": val}, ckpt_dir / "best.pt")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("early stop")
                break

    # ---- final evaluation with the best checkpoint ----
    state = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    thr = state["threshold"]

    results = {"backbone": args.backbone, "val": state["val"], "eval": {}}
    eval_sets = {
        "gold_1000": (Path(cfg["paths"]["gold_dir"]) / "gold_1000.parquet", "label_gold"),
        "gold_test_reserve": (Path(cfg["paths"]["gold_dir"]) / "gold_test_reserve.parquet",
                              "label_gold"),
        "silver_eval": (silver_dir / "silver_eval.parquet", "label_silver"),
    }
    for name, (path, col) in eval_sets.items():
        if not path.exists():
            continue
        df = pd.read_parquet(path).dropna(subset=[col])
        df[col] = df[col].astype(int)
        if args.smoke:
            df = df.head(100)
        loader = DataLoader(PairDataset(df, col), batch_size=batch_size * 2,
                            collate_fn=collate)
        probs, ys = predict(model, loader, device)
        results["eval"][name] = metrics_at(probs, ys, thr)
        r = results["eval"][name]
        print(f"{name:18s} AUROC {r['auroc']:.3f}  F1 {r['f1']:.3f}  "
              f"P {r['precision']:.3f}  R {r['recall']:.3f}  (n={r['n']})")

    out = Path(cfg["paths"]["results_dir"]) / f"baseline_{slug}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"results -> {out}\ncheckpoint -> {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
