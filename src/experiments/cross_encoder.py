"""Part B — Stronger classifier: CROSS-ENCODER + re-run the entanglement diagnostic.

The baseline is a *dual*-encoder: it embeds the JD and the resume separately and the
head only ever sees [jd, res, jd-res]. A sceptic can argue entanglement is an artifact
of that bottleneck — the model never gets to actually read the resume *against* the JD.

A cross-encoder removes that bottleneck: it tokenises `[CLS] jd [SEP] resume [SEP]`
and runs full cross-attention between every JD token and every resume token, then
pools to one joint representation the head reads. This is a strictly stronger model
(it is the standard high-accuracy re-ranker architecture).

The test: train the cross-encoder on the same silver pool, then measure entanglement
in ITS representation space — cos(fit_direction, manip_direction) where both are
computed on the joint embedding. If a full-cross-attention model STILL entangles
style with fit, entanglement is a property of the task/data, not the weak architecture.

Representation space (joint embedding z = pooled [CLS] jd [SEP] resume):
  fit_direction   = mean(z | gold fit) - mean(z | gold not-fit)
  manip_direction = mean(z_manip) - mean(z_orig)        (same JD, resume restyled)
  entanglement    = cos(fit_direction, manip_direction)
This reuses the exact estimators from run_diagnostics (entanglement/detector_a/transfer).

Usage:
  python -m src.experiments.cross_encoder --backbone microsoft/deberta-v3-base --train
  python -m src.experiments.cross_encoder --backbone microsoft/deberta-v3-base --diagnose
  add --smoke for a fast pipeline check.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common.utils import ensure_dirs, load_config, set_seed
from src.train.train_baseline import slugify, best_f1_threshold, metrics_at
from src.diagnostics.run_diagnostics import (normalize, direction, entanglement,
                                             detector_a, transfer_auc, svd_variance,
                                             nn_contamination, detector_b)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 (not fp16): DeBERTa-v3 disentangled attention and E5-large are fp16-unstable in
# the cross-encoder setup — fp16 gradients overflow, the GradScaler skips every step,
# and the backbone never learns (val AUROC stuck at ~0.5, flat loss). bf16 has fp32
# range, is stable, needs no loss scaler, and is fast on the Ada GPU. BERT was fine in
# fp16 but bf16 is harmless there too.
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16


def joint_text(backbone, jd, resume):
    # keep the e5 instruction prefix so the backbone stays in-distribution
    if "e5" in backbone.lower():
        return "query: " + jd, "passage: " + resume
    return jd, resume


class JointDataset(Dataset):
    def __init__(self, df, label_col):
        self.jd = df["jd_text"].tolist()
        self.res = df["resume_text"].tolist()
        self.y = df[label_col].astype(np.float32).values

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.jd[i], self.res[i], self.y[i]


def make_joint_collate(tok, backbone, max_len):
    def collate(batch):
        jds, resumes, ys = zip(*batch)
        pairs = [joint_text(backbone, j, r) for j, r in zip(jds, resumes)]
        a, b = zip(*pairs)
        enc = tok(list(a), list(b), padding=True, truncation="longest_first",
                  max_length=max_len, return_tensors="pt")
        return enc, torch.tensor(ys)
    return collate


class CrossEncoderClassifier(nn.Module):
    def __init__(self, backbone_name):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name, torch_dtype=torch.float32)
        dim = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    @staticmethod
    def mean_pool(out, mask):
        h = out.last_hidden_state
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def embed(self, enc):
        return self.mean_pool(self.backbone(**enc), enc["attention_mask"])

    def forward(self, enc):
        return self.head(self.embed(enc)).squeeze(-1)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, ys = [], []
    for enc, y in loader:
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.autocast("cuda", AMP_DTYPE, enabled=DEVICE == "cuda"):
            logits = model(enc)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


@torch.no_grad()
def embed_pairs(model, tok, backbone, jds, resumes, max_len, bs):
    """Joint embeddings z for aligned (jd, resume) lists — the diagnostic rep."""
    model.eval()
    ds = JointDataset(pd.DataFrame({"jd_text": jds, "resume_text": resumes,
                                    "_y": np.zeros(len(jds))}), "_y")
    col = make_joint_collate(tok, backbone, max_len)
    dl = DataLoader(ds, batch_size=bs, collate_fn=col)
    out = []
    for enc, _ in dl:
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.autocast("cuda", AMP_DTYPE, enabled=DEVICE == "cuda"):
            out.append(model.embed(enc).float().cpu().numpy())
    return np.vstack(out)


def train(cfg, backbone, smoke):
    set_seed(cfg["seed"]); t = cfg["training"]
    slug = slugify(backbone)
    silver = Path(cfg["paths"]["silver_dir"])
    tr = pd.read_parquet(silver / "silver_pool.parquet")
    va = pd.read_parquet(silver / "val_pairs.parquet")
    if smoke:
        tr, va = tr.head(200), va.head(100)
    large = "large" in backbone.lower()
    max_len = 384 if not smoke else 192
    bs = 2 if large else 6
    accum = max(1, 16 // bs)
    n_pos = int((tr.label_silver == 1).sum()); n_neg = len(tr) - n_pos
    pos_w = torch.tensor(n_neg / max(n_pos, 1), device=DEVICE)

    tok = AutoTokenizer.from_pretrained(backbone)
    col = make_joint_collate(tok, backbone, max_len)
    tl = DataLoader(JointDataset(tr, "label_silver"), batch_size=bs, shuffle=True, collate_fn=col)
    vl = DataLoader(JointDataset(va, "label_silver"), batch_size=bs * 2, collate_fn=col)

    model = CrossEncoderClassifier(backbone).to(DEVICE)
    if large:
        model.backbone.gradient_checkpointing_enable()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": float(t["encoder_lr"])},
        {"params": model.head.parameters(), "lr": float(t["head_lr"])}])
    # scaler only for fp16; bf16 needs no loss scaling (enabled=False → pass-through)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda" and AMP_DTYPE == torch.float16)

    ck = Path(cfg["paths"]["checkpoints_dir"]) / f"cross_{slug}"
    ck.mkdir(parents=True, exist_ok=True)
    best, patience = -1.0, t["early_stop_patience"]
    epochs = 1 if smoke else t["max_epochs"]
    print(f"[cross] {backbone} | train {len(tr)} ({n_pos} pos) | bs {bs}x{accum} | maxlen {max_len}")
    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad(); run = 0.0; t0 = time.time()
        for step, (enc, y) in enumerate(tqdm(tl, desc=f"ep{ep}", unit="b")):
            enc = {k: v.to(DEVICE) for k, v in enc.items()}; y = y.to(DEVICE)
            with torch.autocast("cuda", AMP_DTYPE, enabled=DEVICE == "cuda"):
                loss = loss_fn(model(enc), y) / accum
            scaler.scale(loss).backward(); run += loss.item() * accum
            if (step + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
        p, ys = predict(model, vl); thr = best_f1_threshold(p, ys)
        val = metrics_at(p, ys, thr)
        print(f"ep{ep}: loss {run/len(tl):.4f} | val F1 {val['f1']:.3f} AUROC {val['auroc']:.3f} | {(time.time()-t0)/60:.1f}m")
        if val["f1"] > best:
            best, patience = val["f1"], t["early_stop_patience"]
            torch.save({"model": model.state_dict(), "backbone": backbone,
                        "threshold": thr, "val": val, "max_len": max_len}, ck / "best.pt")
        else:
            patience -= 1
            if patience <= 0:
                print("early stop"); break
    print(f"[cross] checkpoint -> {ck/'best.pt'}")


def diagnose(cfg, backbone, smoke):
    slug = slugify(backbone)
    ck = Path(cfg["paths"]["checkpoints_dir"]) / f"cross_{slug}" / "best.pt"
    st = torch.load(ck, map_location=DEVICE, weights_only=False)
    max_len = st.get("max_len", 384); thr = st["threshold"]
    model = CrossEncoderClassifier(backbone).to(DEVICE)
    model.load_state_dict(st["model"]); model.eval()
    tok = AutoTokenizer.from_pretrained(backbone)
    bs = 4 if "large" in backbone.lower() else 8

    # gold (fit direction) — embed jd vs resume jointly, use gold labels
    gold = pd.concat([pd.read_parquet(p) for p in sorted(Path(cfg["paths"]["gold_dir"]).glob("gold_*.parquet"))],
                     ignore_index=True).dropna(subset=["label_gold"])
    gold["label_gold"] = gold["label_gold"].astype(int)
    if smoke:
        gold = gold.head(200)
    gZ = embed_pairs(model, tok, backbone, gold.jd_text.tolist(), gold.resume_text.tolist(), max_len, bs)
    gy = gold.label_gold.values

    # silver joint reps for NN-contamination + Mahalanobis (fuller battery)
    sil = pd.read_parquet(Path(cfg["paths"]["silver_dir"]) / "silver_pool.parquet")
    if smoke:
        sil = sil.head(400)
    sZ = embed_pairs(model, tok, backbone, sil.jd_text.tolist(), sil.resume_text.tolist(), max_len, bs)
    sy = sil.label_silver.astype(int).values

    manip_dir = Path(cfg["paths"]["manipulated_dir"])
    cells, cellZ = {}, {}
    files = sorted(manip_dir.glob("*.parquet"))
    if smoke:
        files = files[:2]
    for p in files:
        if p.name == "manip_subset.parquet":
            continue
        df = pd.read_parquet(p)
        if "excluded" in df.columns:
            df = df[~df.excluded]
        if smoke:
            df = df.head(60)
        jd = df.jd_text.tolist()
        zo = embed_pairs(model, tok, backbone, jd, df.resume_text_original.tolist(), max_len, bs)
        zm = embed_pairs(model, tok, backbone, jd, df.resume_text_manipulated.tolist(), max_len, bs)
        strat, attacker = p.stem.rsplit("_", 1)
        key = f"{strat}|{attacker}"
        ent = entanglement(gZ, gy, zo, zm)
        ent["detector_a_auroc"] = detector_a(zo, zm)
        ent["detector_b_auroc"] = detector_b(sZ, zo, zm)          # Mahalanobis (fuller)
        ent["svd_explained_variance"] = svd_variance(zo, zm)      # SVD scree (fuller)
        ent["nn_contamination"] = nn_contamination(sZ, sy, zo, zm)  # NN drift (fuller)
        # ASR in this rep's classifier: recompute head decisions
        po = (model_head_prob(model, zo) >= thr)
        pm = (model_head_prob(model, zm) >= thr)
        yy = df.label_gold.astype(int).values
        nf = yy == 0
        k = int((~po[nf] & pm[nf]).sum()); n = int(nf.sum())
        ent["asr"] = {"successes": k, "n_notfit": n, "asr": k / n if n else 0.0}
        cells[key] = ent
        cellZ[key] = (zo, zm)

    # cross-strategy / cross-model transfer retention on joint reps
    def retention(prefix_by):
        keys = list(cellZ)
        groups = {}
        for k in keys:
            strat, att = k.split("|")
            g = att if prefix_by == "model" else strat
            groups.setdefault(g, []).append(k)
        within, cross = [], []
        for k in keys:
            zo, zm = cellZ[k]
            for k2 in keys:
                if k2 == k:
                    continue
                a = transfer_auc(cellZ[k2][0], cellZ[k2][1], zo, zm)
                sg = (k.split("|")[1] if prefix_by == "model" else k.split("|")[0])
                sg2 = (k2.split("|")[1] if prefix_by == "model" else k2.split("|")[0])
                (within if sg == sg2 else cross).append(a)
        return float(np.mean(cross) / (np.mean(within) + 1e-9)) if within and cross else None

    # gold P/R/F1 (comparable to the dual-encoders' gold metrics)
    gp = model_head_prob(model, gZ)
    gpred = (gp >= thr).astype(int)
    gold_metrics = {
        "auroc": float(roc_auc_score(gy, gp)),
        "pr_auc": float(average_precision_score(gy, gp)),
        "balanced_accuracy": float(balanced_accuracy_score(gy, gpred)),
        "f1": float(f1_score(gy, gpred, zero_division=0)),
        "precision": float(precision_score(gy, gpred, zero_division=0)),
        "recall": float(recall_score(gy, gpred, zero_division=0)),
        "n": int(len(gy)), "positive_rate": float(gy.mean()),
    }

    out = {
        "backbone": backbone, "checkpoint": str(ck), "val": st["val"],
        "gold": gold_metrics,
        "n_cells": len(cells),
        "entanglement_mean": float(np.mean([c["entanglement_cosine"] for c in cells.values()])),
        "sig_cells": int(sum(c["significant"] for c in cells.values())),
        "detector_a_mean": float(np.mean([c["detector_a_auroc"] for c in cells.values()])),
        "detector_b_mean": float(np.mean([c["detector_b_auroc"] for c in cells.values()])),
        "svd_pc1_mean": float(np.mean([c["svd_explained_variance"][0] for c in cells.values()])),
        "nn_orig_fit_mean": float(np.mean([c["nn_contamination"]["orig_fit_frac"] for c in cells.values()])),
        "nn_manip_fit_mean": float(np.mean([c["nn_contamination"]["manip_fit_frac"] for c in cells.values()])),
        "transfer_cross_model": retention("model"),
        "transfer_cross_strategy": retention("strategy"),
        "asr_pooled": _pool_asr(cells),
        "cells": cells,
    }
    R = Path(cfg["paths"]["results_dir"]) / f"cross_encoder_diag_{slug}.json"
    R.write_text(json.dumps(out, indent=2))
    print(f"[cross] mean entanglement {out['entanglement_mean']:+.3f} | sig {out['sig_cells']}/{len(cells)} "
          f"| gold AUROC {gold_metrics['auroc']:.3f} F1 {gold_metrics['f1']:.3f} "
          f"P {gold_metrics['precision']:.3f} R {gold_metrics['recall']:.3f} "
          f"| ASR {out['asr_pooled']['asr']:.3f}\n         -> {R}")


@torch.no_grad()
def model_head_prob(model, Z):
    z = torch.tensor(Z, dtype=torch.float32, device=DEVICE)
    return torch.sigmoid(model.head(z).squeeze(-1).float()).cpu().numpy()


def _pool_asr(cells):
    k = sum(c["asr"]["successes"] for c in cells.values())
    n = sum(c["asr"]["n_notfit"] for c in cells.values())
    return {"successes": k, "n_notfit": n, "asr": k / n if n else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config); ensure_dirs(cfg)
    if a.train:
        train(cfg, a.backbone, a.smoke)
    if a.diagnose:
        diagnose(cfg, a.backbone, a.smoke)
    if not (a.train or a.diagnose):
        ap.error("pass --train and/or --diagnose")


if __name__ == "__main__":
    main()
