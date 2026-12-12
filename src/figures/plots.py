"""One function per dissertation figure. Each reads real result/data files and
returns a matplotlib Figure; missing-data figures return None so the notebook
degrades gracefully until the last runs land. Palette/entity colours from style.py.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrow

from src.figures import style as S

CELL = lambda k: (k.split("|")[0], k.split("|")[1])  # "strategy|attacker"


# ---------- A. dataset & labeling ----------

def a1_keyword_distribution():
    p = S.DATA / "pairs" / "silver_pool.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    top = df["primary_keyword_resume"].value_counts().head(20)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top.index, top.values, color=S.BACKBONE_COLORS["bert-base-uncased"],
            height=0.7)
    ax.set_xlabel("resume count (train pool)")
    ax.set_title("Top 20 primary keywords — IT-domain concentration", loc="left")
    return fig


def a3_label_agreement():
    """Keyword vs LLM-judge confusion matrices (gold & silver)."""
    gold = pd.concat([pd.read_parquet(p)
                      for p in sorted((S.DATA / "gold").glob("gold_*.parquet"))],
                     ignore_index=True)
    silver = pd.read_parquet(S.DATA / "silver" / "silver_pool.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, df, col, title in [
            (axes[0], gold, "label_gold", "Keyword rule vs Gold (Sonnet)"),
            (axes[1], silver, "label_silver", "Keyword rule vs Silver (Haiku)")]:
        cm = pd.crosstab(df["label_keyword"], df[col])
        cm = cm.reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        total = cm.values.sum()
        im = ax.imshow(cm.values, cmap=S.SEQ_BLUE)
        agree = np.trace(cm.values) / total
        for i in range(2):
            for j in range(2):
                v = cm.values[i, j]
                ax.text(j, i, f"{v}\n{v / total:.0%}", ha="center", va="center",
                        color="white" if v > cm.values.max() * 0.5 else S.INK,
                        fontweight="bold", fontsize=10)
        ax.set_xticks([0, 1], ["not-fit", "fit"])
        ax.set_yticks([0, 1], ["not-fit", "fit"])
        ax.set_xlabel("LLM judge"); ax.set_ylabel("keyword rule")
        ax.set_title(f"{title} — agreement {agree:.1%}", loc="left", fontsize=10)
        ax.grid(False)
    fig.tight_layout()
    return fig


def a4_fit_rate_consistency():
    rows = []
    for pool, col in [("gold_1000", "label_gold"), ("gold_test_reserve", "label_gold"),
                      ("silver_pool", "label_silver"), ("val_pairs", "label_silver"),
                      ("silver_eval", "label_silver")]:
        for d in ("gold", "silver"):
            p = S.DATA / d / f"{pool}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                rows.append((pool, df[col].mean()))
                break
    if not rows:
        return None
    labels, vals = zip(*rows)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    colors = [S.BACKBONE_COLORS["intfloat/e5-large-v2"] if "gold" in l
              else S.BACKBONE_COLORS["bert-base-uncased"] for l in labels]
    ax.bar(labels, [v * 100 for v in vals], color=colors, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 100 + 0.4, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_ylabel("fit rate (%)")
    ax.set_title("Fit rate is stable across pools and both judges (~12%)", loc="left")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return fig


# ---------- B. classifiers ----------

def b1_training_curves():
    curves = S.parse_training_curves()
    if not curves:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, df in curves.items():
        c = S.BACKBONE_COLORS.get(name, S.MUTED)
        axes[0].plot(df.epoch, df.loss, "-o", color=c, label=S.BACKBONE_SHORT.get(name, name), ms=5)
        axes[1].plot(df.epoch, df.val_auroc, "-o", color=c, ms=5,
                     label=S.BACKBONE_SHORT.get(name, name))
    axes[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
    axes[1].set(xlabel="epoch", ylabel="validation AUROC", title="Validation AUROC")
    axes[1].axhline(0.5, color=S.MUTED, ls=":", lw=1)
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Stage-1 fine-tuning curves", x=0.02, ha="left", fontweight="bold")
    return fig


def b2_baseline_bars():
    metrics = ["auroc", "f1", "precision", "recall"]
    evalset = "gold_1000"
    data = {}
    for bb, slug in S.backbone_slugs().items():
        d = S.load_json(f"baseline_{slug}")
        if d and evalset in d["eval"]:
            data[bb] = [d["eval"][evalset][m] for m in metrics]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(metrics)); w = 0.25
    for i, (bb, vals) in enumerate(data.items()):
        ax.bar(x + (i - 1) * w, vals, w, color=S.BACKBONE_COLORS[bb],
               label=S.BACKBONE_SHORT[bb])
    ax.set_xticks(x, [m.upper() for m in metrics])
    ax.set_ylabel("score"); ax.set_ylim(0, 1)
    ax.axhline(0.5, color=S.MUTED, ls=":", lw=1)
    ax.legend(frameon=False, fontsize=9, ncol=3)
    ax.set_title("Stage-1 baselines on the gold evaluation set", loc="left")
    return fig


def b3_confusion_matrices():
    """Reconstructed from saved precision/recall/positive_rate/n per backbone."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    any_data = False
    for ax, (bb, slug) in zip(axes, S.backbone_slugs_all().items()):
        d = S.load_json(f"baseline_{slug}")
        if not d or "gold_1000" not in d["eval"]:
            ax.axis("off"); continue
        any_data = True
        e = d["eval"]["gold_1000"]
        n, pr = e["n"], e["positive_rate"]
        P = round(n * pr); N = n - P
        tp = round(e["recall"] * P)
        fp = round(tp / e["precision"]) - tp if e["precision"] > 0 else 0
        fn = P - tp; tn = N - fp
        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, cmap=S.SEQ_BLUE)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                        fontweight="bold",
                        color="white" if cm[i, j] > cm.max() * 0.5 else S.INK)
        ax.set_xticks([0, 1], ["pred not-fit", "pred fit"])
        ax.set_yticks([0, 1], ["not-fit", "fit"])
        ax.set_title(f"{S.BACKBONE_SHORT[bb]}  (AUROC {e['auroc']:.2f})", fontsize=10)
        ax.grid(False)
    if not any_data:
        return None
    fig.suptitle("Confusion matrices on gold, F1-tuned threshold", x=0.02,
                 ha="left", fontweight="bold")
    return fig


# ---------- C. attacks ----------

def c1_bertscore_heatmap():
    import json
    p = S.DATA / "manipulated" / "bertscore_report.json"
    if not p.exists():
        return None
    rep = json.loads(p.read_text())
    grid = pd.DataFrame(index=S.STRATEGY_ORDER, columns=S.ATTACKER_ORDER, dtype=float)
    excl = grid.copy()
    for r in rep:
        strat, att = r["file"].replace(".parquet", "").rsplit("_", 1)
        if strat in grid.index and att in grid.columns:
            grid.loc[strat, att] = r["mean_f1"]
            excl.loc[strat, att] = r["excluded"] / r["n"] * 100
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(grid.values.astype(float), cmap=S.SEQ_BLUE, vmin=0.84, vmax=0.96)
    for i in range(len(grid.index)):
        for j in range(len(grid.columns)):
            ax.text(j, i, f"{grid.values[i,j]:.2f}\n({excl.values[i,j]:.0f}% excl)",
                    ha="center", va="center", fontsize=8,
                    color="white" if grid.values[i, j] > 0.90 else S.INK)
    ax.set_xticks(range(4), S.ATTACKER_ORDER)
    ax.set_yticks(range(4), [s.replace("_", "\n") for s in S.STRATEGY_ORDER])
    ax.set_title("BERTScore fidelity: mean F1 & exclusion rate", loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean BERTScore F1", shrink=0.8)
    return fig


# ---------- D. diagnostics ----------

def _diag(slug, ft=True):
    return S.load_json(f"diagnostics_{slug}{'_ft' if ft else ''}")


def d0_pca_map(backbone="intfloat/e5-large-v2", strat="professional_rewrite",
               attacker="sonnet"):
    """Embedding geometry projected onto the 2D plane SPANNED by fit_direction
    and manip_direction. In this basis the two direction arrows are angle-faithful
    (their cosine is exactly the reported entanglement), and the x-axis literally
    reads 'position along the fit axis'. This avoids the angle distortion a
    generic PCA projection of high-dim unit vectors would introduce."""
    slug = S.backbone_slugs_all()[backbone]
    gold = S.load_embeddings(slug, "gold")
    orig = S.load_embeddings(slug, "manip_originals")
    manip = S.load_embeddings(slug, f"manip_{strat}_{attacker}")
    if gold is None or orig is None or manip is None:
        return None
    gy = S.gold_labels().reindex(gold["pair_id"]).values

    # apply the SAME BERTScore fidelity filter the diagnostics use, so this
    # figure's cosine matches the heatmap (keep only >= 0.85 fidelity pairs)
    mdf = pd.read_parquet(S.DATA / "manipulated" / f"{strat}_{attacker}.parquet")
    keep = ~mdf["excluded"].values if "excluded" in mdf.columns \
        else np.ones(len(mdf), bool)
    oidx = {p: i for i, p in enumerate(orig["pair_id"])}
    rows = np.array([oidx[i] for i in mdf["pair_id"].values[keep]])

    def pair(jd, res):
        return np.concatenate([jd, res, jd - res], 1).astype(float)
    Xg = pair(gold["jd_final"], gold["resume_final"])
    Xo = pair(orig["jd_final"][rows], orig["resume_final"][rows])
    Xm = pair(orig["jd_final"][rows], manip["resume_final"][keep])  # shares orig JD

    def unit(v):
        return v / (np.linalg.norm(v) + 1e-9)
    fit_dir = unit(Xg[gy == 1].mean(0) - Xg[gy == 0].mean(0))
    manip_dir = unit(Xm.mean(0) - Xo.mean(0))
    cos = float(fit_dir @ manip_dir)

    # orthonormal basis of the (fit_dir, manip_dir) plane via Gram-Schmidt
    e1 = fit_dir
    e2 = unit(manip_dir - (manip_dir @ e1) * e1)
    proj = lambda X: np.c_[(X - Xo.mean(0)) @ e1, (X - Xo.mean(0)) @ e2]
    zg, zo, zm = proj(Xg), proj(Xo), proj(Xm)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(zg[gy == 0, 0], zg[gy == 0, 1], s=10, c=S.MUTED, alpha=0.25, label="gold not-fit")
    ax.scatter(zg[gy == 1, 0], zg[gy == 1, 1], s=10, c=S.STATUS["good"], alpha=0.45, label="gold fit")
    for a, b in zip(zo[::4], zm[::4]):  # per-resume shift arrows (a sample)
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(color=S.MUTED, lw=0.4, alpha=0.5, arrowstyle="->"))
    ax.scatter(zo[:, 0], zo[:, 1], s=14, c=S.BACKBONE_COLORS["bert-base-uncased"],
               label="original", edgecolor="white", linewidth=0.3, zorder=3)
    ax.scatter(zm[:, 0], zm[:, 1], s=14, c=S.STRATEGY_COLORS["multi_pass"],
               label="manipulated", edgecolor="white", linewidth=0.3, zorder=3)
    sc = np.abs(np.r_[zo, zm]).max() * 0.7
    ax.annotate("", xy=(sc, 0), xytext=(0, 0),
                arrowprops=dict(color=S.STATUS["good"], width=2.5, headwidth=11), zorder=5)
    ax.annotate("", xy=(cos * sc, np.sqrt(max(1 - cos**2, 0)) * sc), xytext=(0, 0),
                arrowprops=dict(color=S.STRATEGY_COLORS["multi_pass"], width=2.5, headwidth=11), zorder=5)
    ax.text(0.02, 0.97,
            f"fit_direction (green) →\nmanip_direction (red)\ncos = {cos:+.2f}  "
            f"(angle {np.degrees(np.arccos(cos)):.0f}°)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec=S.GRID))
    ax.axhline(0, color=S.GRID, lw=0.8); ax.axvline(0, color=S.GRID, lw=0.8)
    ax.set(xlabel="position along fit axis  →  more 'fit'",
           ylabel="orthogonal manip. component",
           title=f"Embedding geometry: {S.BACKBONE_SHORT[backbone]} — {strat} / {attacker}")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_aspect("equal", adjustable="datalim")
    return fig


def d1_entanglement_heatmap(ft=True):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    got = False
    for k, (ax, (bb, slug)) in enumerate(zip(axes, S.backbone_slugs_all().items())):
        d = _diag(slug, ft)
        if not d:
            ax.axis("off"); continue
        got = True
        grid = np.full((4, 4), np.nan)
        sig = np.zeros((4, 4), bool)
        for key, v in d["cells"].items():
            strat, att = CELL(key)
            if strat in S.STRATEGY_ORDER and att in S.ATTACKER_ORDER:
                i, j = S.STRATEGY_ORDER.index(strat), S.ATTACKER_ORDER.index(att)
                grid[i, j] = v["reps"]["pair"]["entanglement_cosine"]
                sig[i, j] = v["reps"]["pair"]["significant"]
        im = ax.imshow(grid, cmap=S.DIVERGING, vmin=-0.8, vmax=0.8)
        for i in range(4):
            for j in range(4):
                star = "*" if sig[i, j] else ""
                ax.text(j, i, f"{grid[i,j]:+.2f}{star}", ha="center",
                        va="center", fontsize=8.5, color=S.INK)
        ax.set_xticks(range(4), S.ATTACKER_ORDER, fontsize=8)
        if k == 0:  # only leftmost panel carries y labels (no bleed into neighbours)
            ax.set_yticks(range(4), [s.replace("_", "\n") for s in S.STRATEGY_ORDER],
                          fontsize=8)
        else:
            ax.set_yticks(range(4), [])
        ax.set_title(f"{S.BACKBONE_SHORT[bb]}  ({int(sig.sum())}/16 sig.)", fontsize=10)
        ax.grid(False)
    if not got:
        return None
    fig.suptitle("Entanglement cosine  (* = significant vs permutation null)  — "
                 "manipulation direction vs fit direction", x=0.02, ha="left",
                 fontweight="bold")
    fig.colorbar(im, ax=axes, label="cos(fit_dir, manip_dir)", shrink=0.7)
    return fig


def d2_forest(backbone="intfloat/e5-large-v2", ft=True):
    slug = S.backbone_slugs()[backbone]
    d = _diag(slug, ft)
    if not d:
        return None
    rows = []
    for key, v in d["cells"].items():
        r = v["reps"]["pair"]
        rows.append((key.replace("|", " / "), r["entanglement_cosine"],
                     r["ci95"][0], r["ci95"][1], r["significant"]))
    rows.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for i, (lab, cos, lo, hi, s) in enumerate(rows):
        c = S.STATUS["good"] if s and cos > 0 else (
            S.STATUS["critical"] if s and cos < 0 else S.MUTED)
        ax.plot([lo, hi], [i, i], color=c, lw=2)
        ax.plot(cos, i, "o", color=c, ms=6)
    ax.axvline(0, color=S.INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("entanglement cosine (95% bootstrap CI)")
    ax.set_title(f"{S.BACKBONE_SHORT[backbone]}: per-cell entanglement with CIs",
                 loc="left")
    return fig


def d3_architecture_gradient():
    rows = []
    for bb, slug in S.backbone_slugs().items():
        for ft in (False, True):
            d = _diag(slug, ft)
            if not d:
                continue
            coss = [v["reps"]["pair"]["entanglement_cosine"] for v in d["cells"].values()]
            n_sig = sum(v["reps"]["pair"]["significant"] for v in d["cells"].values())
            rows.append((S.BACKBONE_SHORT[bb], "fine-tuned" if ft else "frozen",
                         n_sig, np.mean(coss), bb))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df = pd.DataFrame(rows, columns=["bb", "state", "nsig", "meancos", "full"])
    order = ["BERT", "DeBERTa-v3", "E5-large"]
    x = np.arange(len(order)); w = 0.35
    for k, state in enumerate(["frozen", "fine-tuned"]):
        sub = df[df.state == state].set_index("bb").reindex(order)
        cols = [S.BACKBONE_COLORS[b] for b in
                ["bert-base-uncased", "microsoft/deberta-v3-base", "intfloat/e5-large-v2"]]
        alpha = 0.55 if state == "frozen" else 1.0
        axes[0].bar(x + (k - 0.5) * w, sub.nsig, w, color=cols, alpha=alpha,
                    label=state, edgecolor=S.INK, linewidth=0.4)
        axes[1].bar(x + (k - 0.5) * w, sub.meancos, w, color=cols, alpha=alpha,
                    edgecolor=S.INK, linewidth=0.4)
    axes[0].set(xticks=x, ylabel="significant cells (of 16)",
                title="Entanglement prevalence")
    axes[0].set_xticks(x, order); axes[1].set_xticks(x, order)
    axes[1].set(ylabel="mean cosine", title="Mean entanglement strength")
    axes[0].legend(frameon=False, fontsize=9, title="weights")
    fig.suptitle("Architecture gradient: retrieval-tuned E5 entangles most",
                 x=0.02, ha="left", fontweight="bold")
    return fig


def d4_detector_ab(backbone="intfloat/e5-large-v2", ft=True):
    slug = S.backbone_slugs()[backbone]
    d = _diag(slug, ft)
    if not d:
        return None
    SHORT = {"professional_rewrite": "prof", "structural_reorganize": "struct",
             "keyword_optimize": "keyword", "multi_pass": "multi"}
    keys = sorted(d["cells"])
    a = [d["cells"][k]["reps"]["pair"]["detector_a_auroc"] for k in keys]
    b = [d["cells"][k]["reps"]["pair"]["detector_b_auroc"] for k in keys]
    labels = [f"{SHORT.get(k.split('|')[0], k.split('|')[0])}\n{k.split('|')[1]}"
              for k in keys]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(keys)); w = 0.4
    ax.bar(x - w / 2, a, w, color=S.BACKBONE_COLORS["bert-base-uncased"], label="Detector A (directional)")
    ax.bar(x + w / 2, b, w, color=S.STRATEGY_COLORS["multi_pass"], label="Detector B (Mahalanobis)")
    ax.axhline(0.5, color=S.INK2, ls=":", lw=1, label="chance")
    ax.set_xticks(x, labels, fontsize=7.5, rotation=90)
    ax.set_ylabel("AUROC")
    ax.set_title(f"{S.BACKBONE_SHORT[backbone]}: directional detection works, "
                 f"Mahalanobis fails (< chance)", loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def d5_layerwise_probing():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    got = False
    for bb, slug in S.backbone_slugs().items():
        d = _diag(slug, True)
        if not d:
            continue
        got = True
        # average probing AUROC across cells per layer
        layer_vals = {}
        for v in d["cells"].values():
            for lname, auc in v["probing"].items():
                layer_vals.setdefault(lname, []).append(auc)
        layers = sorted(layer_vals, key=lambda s: int(s[1:]))
        means = [np.mean(layer_vals[l]) for l in layers]
        ax.plot([int(l[1:]) for l in layers], means, "-o",
                color=S.BACKBONE_COLORS[bb], label=S.BACKBONE_SHORT[bb], ms=6)
    if not got:
        return None
    ax.set(xlabel="layer depth", ylabel="probe AUROC (orig vs manip)",
           title="Layer-wise probing: where the manipulation fingerprint emerges")
    ax.legend(frameon=False, fontsize=9)
    return fig


def d7_transfer_matrices(backbone="intfloat/e5-large-v2", ft=True):
    slug = S.backbone_slugs()[backbone]
    d = _diag(slug, ft)
    if not d or "transfer" not in d:
        return None
    # build cross-model matrix averaged over strategies
    import re
    mm = {}
    for key, mat in d["transfer"].items():
        if key.startswith("model@"):
            for pair, auc in mat.items():
                a1, a2 = pair.split("->")
                mm.setdefault((a1, a2), []).append(auc)
    atk = S.ATTACKER_ORDER
    M = np.array([[np.mean(mm.get((a, b), [np.nan])) for b in atk] for a in atk])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(M, cmap=S.SEQ_BLUE, vmin=0.5, vmax=1.0)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.75 else S.INK)
    ax.set_xticks(range(4), atk); ax.set_yticks(range(4), atk)
    ax.set_xlabel("tested on"); ax.set_ylabel("direction from")
    ax.set_title(f"{S.BACKBONE_SHORT[backbone]}: cross-model direction transfer",
                 loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="transfer AUROC", shrink=0.8)
    return fig


def d8_svd_scree(backbone="intfloat/e5-large-v2", ft=True):
    slug = S.backbone_slugs()[backbone]
    d = _diag(slug, ft)
    if not d:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, v in d["cells"].items():
        ev = v["reps"]["pair"].get("svd_explained_variance")
        if ev:
            strat, att = CELL(key)
            ax.plot(range(1, len(ev) + 1), np.cumsum(ev),
                    color=S.STRATEGY_COLORS.get(strat, S.MUTED), lw=1, alpha=0.5)
    ax.set(xlabel="principal component", ylabel="cumulative explained variance",
           title=f"{S.BACKBONE_SHORT[backbone]}: is manipulation low-dimensional?")
    ax.axhline(0.9, color=S.INK2, ls=":", lw=1)
    handles = [plt.Line2D([], [], color=c, label=s.replace("_", " "))
               for s, c in S.STRATEGY_COLORS.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    return fig


def d9_nn_contamination(backbone="intfloat/e5-large-v2", ft=True):
    slug = S.backbone_slugs()[backbone]
    d = _diag(slug, ft)
    if not d:
        return None
    keys = sorted(d["cells"])
    orig = [d["cells"][k]["reps"]["pair"]["nn_contamination"]["orig_fit_frac"] for k in keys]
    man = [d["cells"][k]["reps"]["pair"]["nn_contamination"]["manip_fit_frac"] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(keys)); w = 0.4
    ax.bar(x - w / 2, orig, w, color=S.MUTED, label="original resume")
    ax.bar(x + w / 2, man, w, color=S.STRATEGY_COLORS["keyword_optimize"],
           label="manipulated resume")
    ax.set_xticks(x, [k.replace("|", "\n") for k in keys], fontsize=6, rotation=90)
    ax.set_ylabel("fraction of 10-NN that are fit")
    ax.set_title(f"{S.BACKBONE_SHORT[backbone]}: rewriting moves resumes into "
                 f"'qualified' neighbourhoods", loc="left")
    ax.legend(frameon=False, fontsize=9)
    return fig


# ---------- E. defense ----------

def e1_defense_asr():
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    got = False
    for ax, (bb, slug) in zip(axes, S.backbone_slugs_all().items()):
        d = S.load_json(f"defense_{slug}")
        if not d:
            ax.axis("off"); continue
        got = True
        df = pd.DataFrame(d["configs"])
        base = df[df.lambda1 == 0]["mean_attack_success_rate"].iloc[0]
        for margin in sorted(df.margin.unique()):
            sub = df[df.margin == margin].sort_values("lambda1")
            ax.plot(sub.lambda1, sub.mean_attack_success_rate * 100, "-o",
                    label=f"margin {margin}", ms=5)
        ax.axhline(base * 100, color=S.STATUS["critical"], ls="--", lw=1,
                   label="undefended")
        ax.set(xlabel="λ₁ (triplet weight)",
               title=S.BACKBONE_SHORT[bb])
        ax.legend(frameon=False, fontsize=8)
    if not got:
        return None
    axes[0].set_ylabel("mean attack success rate (%)")
    fig.suptitle("Dual-stream defense reduces attack success", x=0.02, ha="left",
                 fontweight="bold")
    return fig


def e2_clean_vs_robust():
    fig, ax = plt.subplots(figsize=(6.5, 5))
    got = False
    for bb, slug in S.backbone_slugs_all().items():
        d = S.load_json(f"defense_{slug}")
        if not d:
            continue
        got = True
        df = pd.DataFrame(d["configs"])
        clean = [c["clean"]["auroc"] for c in d["configs"]]
        asr = [c["mean_attack_success_rate"] * 100 for c in d["configs"]]
        ax.scatter(clean, asr, c=S.BACKBONE_COLORS[bb], s=40,
                   label=S.BACKBONE_SHORT[bb], edgecolor="white", linewidth=0.4)
    if not got:
        return None
    ax.set(xlabel="clean AUROC (higher better)",
           ylabel="attack success rate % (lower better)",
           title="Robustness vs clean accuracy — bottom-right is best")
    ax.legend(frameon=False, fontsize=9)
    return fig


def e3_baseline_comparison():
    """Surface baselines on the fine-tuned classifier (same condition): undefended vs
    randomised smoothing vs input purification. The content-invariance defence is a
    different classifier (Table 6.1's same-model comparison) and is deliberately not
    juxtaposed here."""
    rows = []
    for bb, slug in S.backbone_slugs_all().items():
        und = S.load_json(f"stage1_robust_{slug}")
        smo = S.load_json(f"stage1_robust_{slug}_smooth")
        pur = S.load_json(f"purify_{slug}")
        if not (und and smo and pur):
            continue
        prs = [c["pass_rate_notfit"] for c in pur["cells"].values()
               if c.get("pass_rate_notfit") is not None]
        rows.append({"bb": S.BACKBONE_SHORT[bb],
                     "undefended": und["mean_attack_success_rate"] * 100,
                     "smoothing": smo["mean_attack_success_rate"] * 100,
                     "purification": float(np.mean(prs)) * 100})
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("bb")
    methods = ["undefended", "smoothing", "purification"]
    colors = {"undefended": S.MUTED, "smoothing": "#2b6cb0",
              "purification": S.STATUS["critical"]}
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(df)); w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        bars = ax.bar(x + (i - len(methods) / 2 + 0.5) * w, df[m], w,
                      color=colors[m], label=m)
        ax.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=1)
    ax.set_xticks(x, df.index)
    ax.set_ylabel("attack success rate (%)")
    ax.set_title("Surface defences on the fine-tuned classifier:\n"
                 "smoothing does not help; purification backfires", loc="left",
                 fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, ncol=3)
    return fig
