"""STEP 7 — Dual-Stream Disentangled Classifier (task.md Stage 4, D7).

Architecture (proposal fig. 1), operating on frozen cached pair embeddings
[jd, resume, jd - resume]:
    content stream: 2-layer MLP (512) -> classification head (hire / no-hire)
    style stream:   2-layer MLP (512) -> attacker-id head (L3, optional)
The classification head consumes ONLY the content stream; no gradient reaches
the style stream from it (architectural separation).

Losses:
    L1 triplet (margin alpha, semi-hard mining): anchor = original resume pair,
       positive = manipulated version of the SAME resume (same JD),
       negative = opposite-keyword-class pair. Data: Step 4b defense pool ONLY
       (train split; evaluation manipulations never seen - D7).
    L2 BCE classification on silver_pool pair embeddings (silver labels).
    L = lambda1 * L1 + L2      (lambda2 = 1)

Evaluation: clean metrics on gold pairs; robust metrics on the Step 4
manipulated cells (gold labels); attack success rate = fraction of gold-notfit
resumes whose prediction flips to fit under manipulation. The undefended
comparison is lambda1 = 0 (same head, no invariance training).

Run:  python -m src.defense.dual_stream --backbone bert-base-uncased --sweep
      python -m src.defense.dual_stream --backbone ... --lambda1 0.3 --margin 1.0
Requires: defense-pool generation + extract_embeddings rerun (defense_* sets).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

from src.common.utils import ensure_dirs, load_config, set_seed
from src.diagnostics.run_diagnostics import Cache, pair_rep, load_npz
from src.train.train_baseline import slugify

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ATTACKERS = ["llama", "mistral", "qwen", "sonnet"]
ATT_IDX = {a: i for i, a in enumerate(ATTACKERS)}


class _GradReverse(torch.autograd.Function):
    """Identity forward; sign-flipped (scaled) gradient backward. Training the
    content stream to MINIMISE its own loss through this layer maximises the
    adversary's attacker-classification loss -> content becomes attacker-invariant."""
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


class DualStream(nn.Module):
    def __init__(self, in_dim, hidden=512, n_attackers=4):
        super().__init__()
        self.content = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU())
        self.style = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.cls_head = nn.Linear(hidden, 1)        # content ONLY
        self.style_head = nn.Linear(hidden, n_attackers)   # style -> attacker (L3)
        self.adv_head = nn.Linear(hidden, n_attackers)     # content -> attacker via GRL (L3)

    def forward(self, x):
        c = self.content(x)
        return self.cls_head(c).squeeze(-1), c

    def style_logits(self, x):
        return self.style_head(self.style(x))


def semi_hard_triplet(c_a, c_p, c_n_pool, margin):
    """Per anchor, pick a semi-hard negative from the pool: farther than the
    positive but within margin. Fallback: hardest negative."""
    d_ap = (c_a - c_p).pow(2).sum(-1)
    d_an = torch.cdist(c_a, c_n_pool).pow(2)                    # [B, Npool]
    mask = (d_an > d_ap.unsqueeze(1)) & (d_an < (d_ap + margin).unsqueeze(1))
    d_an_masked = torch.where(mask, d_an, torch.full_like(d_an, float("inf")))
    chosen = d_an_masked.min(1).values
    fallback = d_an.min(1).values
    d_sel = torch.where(torch.isfinite(chosen), chosen, fallback)
    return torch.relu(d_ap - d_sel + margin).mean()


def load_defense_triplets(cfg, cache: Cache, slug):
    """(anchor_X, positive_X, keyword_label) from the Step 4b outputs."""
    root = Path(cfg["paths"]["embeddings_dir"]) / slug
    def_dir = Path(cfg["paths"]["manipulated_defense_dir"])
    orig = load_npz(root, "defense_originals")
    orig_idx = {p: i for i, p in enumerate(orig["pair_id"])}
    pool_df = pd.read_parquet(Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet")
    kw = pool_df.set_index("pair_id")["label_keyword"].astype(int)

    anchors, positives, labels = [], [], []
    for p in sorted(def_dir.glob("*.parquet")):
        df = pd.read_parquet(p)
        keep = ~df["excluded"].values if "excluded" in df.columns \
            else np.ones(len(df), bool)
        emb = load_npz(root, f"defense_{p.stem}")
        ids = df["pair_id"].values[keep]
        rows = np.array([orig_idx[i] for i in ids])
        jd = orig["jd_final"][rows].astype(np.float32)
        a = pair_rep(jd, orig["resume_final"][rows].astype(np.float32))
        pos = pair_rep(jd, emb["resume_final"][keep].astype(np.float32))
        anchors.append(a); positives.append(pos)
        labels.append(kw.reindex(ids).values)
    return (np.vstack(anchors), np.vstack(positives),
            np.concatenate(labels).astype(int))


def train_one(cfg, cache: Cache, slug, lam1, margin, epochs=25, seed=42):
    torch.manual_seed(seed)
    A, P, kw = load_defense_triplets(cfg, cache, slug)
    Xs = cache.silver_rep("pair"); ys = cache.silver_y
    # internal split of silver for threshold/early selection
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xs)); n_val = len(Xs) // 10
    vi, ti = idx[:n_val], idx[n_val:]
    Xtr, ytr = torch.tensor(Xs[ti]).to(DEVICE), torch.tensor(ys[ti], dtype=torch.float32).to(DEVICE)
    Xva, yva = torch.tensor(Xs[vi]).to(DEVICE), ys[vi]
    At, Pt = torch.tensor(A).to(DEVICE), torch.tensor(P).to(DEVICE)
    kwt = torch.tensor(kw).to(DEVICE)

    model = DualStream(Xs.shape[1]).to(DEVICE)
    pos_weight = torch.tensor((ytr == 0).sum().item() / max((ytr == 1).sum().item(), 1)).to(DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    B = 512
    best = {"val_f1": -1}

    for epoch in range(epochs):
        model.train()
        perm_c = torch.randperm(len(Xtr), device=DEVICE)
        perm_t = torch.randperm(len(At), device=DEVICE)
        n_steps = max(len(Xtr), len(At)) // B + 1
        for s in range(n_steps):
            ci = perm_c[(s * B) % len(Xtr):(s * B) % len(Xtr) + B]
            logits, _ = model(Xtr[ci])
            loss = bce(logits, ytr[ci])
            if lam1 > 0 and len(At):
                tj = perm_t[(s * B) % len(At):(s * B) % len(At) + B]
                c_a = model.content(At[tj])
                c_p = model.content(Pt[tj])
                neg_mask = kwt[tj] == 0
                # negatives: anchors of the opposite keyword class in batch
                pool0 = c_a[neg_mask]; pool1 = c_a[~neg_mask]
                l1 = 0.0
                if len(pool0) > 1 and len(pool1) > 1:
                    l1 = (semi_hard_triplet(c_a[~neg_mask], c_p[~neg_mask], pool0, margin)
                          + semi_hard_triplet(c_a[neg_mask], c_p[neg_mask], pool1, margin))
                loss = loss + lam1 * l1
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva)[0]).cpu().numpy()
        grid = np.linspace(0.05, 0.95, 91)
        f1s = [f1_score(yva, pv >= t, zero_division=0) for t in grid]
        k = int(np.argmax(f1s))
        if f1s[k] > best["val_f1"]:
            best = {"val_f1": float(f1s[k]), "threshold": float(grid[k]),
                    "state": {kk: v.detach().clone() for kk, v in model.state_dict().items()},
                    "epoch": epoch}
    model.load_state_dict(best["state"])
    return model, best


@torch.no_grad()
def evaluate(model, cache: Cache, threshold):
    model.eval()
    out = {}
    gold_X = torch.tensor(cache.gold_rep("pair")).to(DEVICE)
    probs = torch.sigmoid(model(gold_X)[0]).cpu().numpy()
    y = cache.gold_y
    out["clean"] = {
        "auroc": float(roc_auc_score(y, probs)),
        "f1": float(f1_score(y, probs >= threshold, zero_division=0)),
        "accuracy": float(((probs >= threshold) == y).mean()),
    }
    cells = {}
    for (strat, attacker), cell in cache.cells.items():
        o, m = cache.reps(cell)["pair"]
        po = torch.sigmoid(model(torch.tensor(o).to(DEVICE))[0]).cpu().numpy()
        pm = torch.sigmoid(model(torch.tensor(m).to(DEVICE))[0]).cpu().numpy()
        ids = cell["ids"]
        gold_lab = pd.Series(cache.gold_y, index=cache.gold["pair_id"]).reindex(ids).values
        notfit = gold_lab == 0
        cells[f"{strat}|{attacker}"] = {
            "robust_accuracy": float(((pm >= threshold) == gold_lab).mean()),
            "orig_accuracy": float(((po >= threshold) == gold_lab).mean()),
            "attack_success_rate": float(
                ((po[notfit] < threshold) & (pm[notfit] >= threshold)).mean()),
            "mean_score_delta": float((pm - po).mean()),
        }
    out["cells"] = cells
    asr = np.mean([c["attack_success_rate"] for c in cells.values()])
    out["mean_attack_success_rate"] = float(asr)
    return out


def load_defense_triplets_l3(cfg, cache: Cache, slug):
    """As load_defense_triplets, plus the attacker id (0-3) for each positive
    (manipulated) example — needed to train the style stream / adversary (L3)."""
    root = Path(cfg["paths"]["embeddings_dir"]) / slug
    def_dir = Path(cfg["paths"]["manipulated_defense_dir"])
    orig = load_npz(root, "defense_originals")
    orig_idx = {p: i for i, p in enumerate(orig["pair_id"])}
    pool_df = pd.read_parquet(Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet")
    kw = pool_df.set_index("pair_id")["label_keyword"].astype(int)

    anchors, positives, labels, att = [], [], [], []
    for p in sorted(def_dir.glob("*.parquet")):
        attacker = p.stem.rsplit("_", 1)[1]
        if attacker not in ATT_IDX:
            continue
        df = pd.read_parquet(p)
        keep = ~df["excluded"].values if "excluded" in df.columns else np.ones(len(df), bool)
        emb = load_npz(root, f"defense_{p.stem}")
        ids = df["pair_id"].values[keep]
        rows = np.array([orig_idx[i] for i in ids])
        jd = orig["jd_final"][rows].astype(np.float32)
        anchors.append(pair_rep(jd, orig["resume_final"][rows].astype(np.float32)))
        positives.append(pair_rep(jd, emb["resume_final"][keep].astype(np.float32)))
        labels.append(kw.reindex(ids).values)
        att.append(np.full(len(ids), ATT_IDX[attacker]))
    return (np.vstack(anchors), np.vstack(positives),
            np.concatenate(labels).astype(int), np.concatenate(att).astype(int))


def train_l3(cfg, cache: Cache, slug, lam1, margin, lam_style=1.0, lam_adv=1.0,
             epochs=25, seed=42):
    """Genuine two-stream training: classification + triplet (content), style stream
    predicts the attacker (L2/L3), and an adversarial GRL head pushes the content
    stream to be attacker-invariant."""
    torch.manual_seed(seed)
    A, P, kw, att = load_defense_triplets_l3(cfg, cache, slug)
    Xs = cache.silver_rep("pair"); ys = cache.silver_y
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xs)); n_val = len(Xs) // 10
    vi, ti = idx[:n_val], idx[n_val:]
    Xtr = torch.tensor(Xs[ti]).to(DEVICE); ytr = torch.tensor(ys[ti], dtype=torch.float32).to(DEVICE)
    Xva = torch.tensor(Xs[vi]).to(DEVICE); yva = ys[vi]
    At = torch.tensor(A).to(DEVICE); Pt = torch.tensor(P).to(DEVICE)
    kwt = torch.tensor(kw).to(DEVICE); attt = torch.tensor(att, dtype=torch.long).to(DEVICE)

    model = DualStream(Xs.shape[1]).to(DEVICE)
    pos_weight = torch.tensor((ytr == 0).sum().item() / max((ytr == 1).sum().item(), 1)).to(DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    B = 512
    best = {"val_f1": -1}

    for epoch in range(epochs):
        model.train()
        perm_c = torch.randperm(len(Xtr), device=DEVICE)
        perm_t = torch.randperm(len(At), device=DEVICE)
        n_steps = max(len(Xtr), len(At)) // B + 1
        for s in range(n_steps):
            ci = perm_c[(s * B) % len(Xtr):(s * B) % len(Xtr) + B]
            logits, _ = model(Xtr[ci])
            loss = bce(logits, ytr[ci])
            if len(At):
                tj = perm_t[(s * B) % len(At):(s * B) % len(At) + B]
                c_a = model.content(At[tj]); c_p = model.content(Pt[tj])
                if lam1 > 0:
                    neg_mask = kwt[tj] == 0
                    pool0 = c_a[neg_mask]; pool1 = c_a[~neg_mask]
                    if len(pool0) > 1 and len(pool1) > 1:
                        l1 = (semi_hard_triplet(c_a[~neg_mask], c_p[~neg_mask], pool0, margin)
                              + semi_hard_triplet(c_a[neg_mask], c_p[neg_mask], pool1, margin))
                        loss = loss + lam1 * l1
                # L3a: style stream learns the attacker from the manipulated rep
                loss = loss + lam_style * ce(model.style_head(model.style(Pt[tj])), attt[tj])
                # L3b: adversary makes the content stream attacker-INVARIANT (GRL)
                loss = loss + lam_adv * ce(model.adv_head(grad_reverse(c_p, 1.0)), attt[tj])
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva)[0]).cpu().numpy()
        grid = np.linspace(0.05, 0.95, 91)
        f1s = [f1_score(yva, pv >= t, zero_division=0) for t in grid]
        k = int(np.argmax(f1s))
        if f1s[k] > best["val_f1"]:
            best = {"val_f1": float(f1s[k]), "threshold": float(grid[k]),
                    "state": {kk: v.detach().clone() for kk, v in model.state_dict().items()},
                    "epoch": epoch}
    model.load_state_dict(best["state"])
    return model, best


@torch.no_grad()
def attacker_accuracy(model, cache: Cache):
    """Held-out (eval-cell) attacker-id accuracy from each stream. Disentanglement
    works if style >> chance (captures the signature) and content ~ chance (invariant)."""
    model.eval()
    ys, sp, cp = [], [], []
    for (strat, attacker), cell in cache.cells.items():
        if attacker not in ATT_IDX:
            continue
        _, m = cache.reps(cell)["pair"]
        x = torch.tensor(m).to(DEVICE)
        ys.append(np.full(len(m), ATT_IDX[attacker]))
        sp.append(model.style_head(model.style(x)).argmax(1).cpu().numpy())
        cp.append(model.adv_head(model.content(x)).argmax(1).cpu().numpy())
    y = np.concatenate(ys); sp = np.concatenate(sp); cp = np.concatenate(cp)
    return {"style_attacker_acc": float((sp == y).mean()),
            "content_attacker_acc": float((cp == y).mean()),
            "chance": 1.0 / len(ATTACKERS), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--lambda1", type=float, default=None)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--l3", action="store_true",
                    help="train the style stream + adversarial content invariance (L3)")
    ap.add_argument("--lam-style", type=float, default=1.0)
    ap.add_argument("--lam-adv", type=float, default=1.0)
    ap.add_argument("--finetuned", action="store_true",
                    help="run the defense on the fine-tuned (more-entangled) embedding "
                         "space instead of the frozen backbone (completes the grid)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    # frozen backbone embeddings per proposal; --finetuned uses the fine-tuned space
    slug = slugify(args.backbone) + ("_ft" if args.finetuned else "")
    cache = Cache(cfg, slug)

    if args.l3:
        lam1 = args.lambda1 if args.lambda1 is not None else 0.5
        model, best = train_l3(cfg, cache, slug, lam1, args.margin,
                               lam_style=args.lam_style, lam_adv=args.lam_adv)
        ev = evaluate(model, cache, best["threshold"])
        att = attacker_accuracy(model, cache)
        rec = {"backbone": args.backbone, "device": DEVICE, "lambda1": lam1,
               "margin": args.margin, "lam_style": args.lam_style, "lam_adv": args.lam_adv,
               "val_f1": best["val_f1"], "threshold": best["threshold"],
               "attacker_id": att, **ev}
        out = Path(cfg["paths"]["results_dir"]) / f"defense_l3_{slug}.json"
        out.write_text(json.dumps(rec, indent=2))
        print(f"[L3 {slug}] cleanAUROC={ev['clean']['auroc']:.3f} "
              f"ASR={ev['mean_attack_success_rate']:.3f} | "
              f"style attacker-acc={att['style_attacker_acc']:.3f} "
              f"content attacker-acc={att['content_attacker_acc']:.3f} "
              f"(chance {att['chance']:.2f})")
        print(f"results -> {out}")
        return

    configs = ([(l, m) for l in (0.0, 0.1, 0.3, 0.5, 1.0) for m in (0.5, 1.0, 2.0)]
               if args.sweep else [(args.lambda1 or 0.3, args.margin)])
    results = {"backbone": args.backbone, "configs": []}
    for lam1, margin in configs:
        model, best = train_one(cfg, cache, slug, lam1, margin)
        ev = evaluate(model, cache, best["threshold"])
        rec = {"lambda1": lam1, "margin": margin, "val_f1": best["val_f1"],
               "threshold": best["threshold"], **ev}
        results["configs"].append(rec)
        print(f"lam1={lam1:<4} a={margin:<4} valF1={best['val_f1']:.3f} "
              f"cleanF1={ev['clean']['f1']:.3f} cleanAUROC={ev['clean']['auroc']:.3f} "
              f"ASR={ev['mean_attack_success_rate']:.3f}")

    out = Path(cfg["paths"]["results_dir"]) / f"defense_{slug}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
