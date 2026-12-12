"""Shared plotting style, validated palette, and data loaders for all figures.

Palette from the dataviz reference instance (validated colorblind-safe, print-ok):
categorical hues assigned in fixed order to backbones and attack strategies so
colour follows the entity, never its rank, across every figure in the paper.
"""

import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

# --- validated categorical palette (light mode) ---
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

# entity -> fixed hue (validated subsets, CVD-safe)
BACKBONE_COLORS = {
    "bert-base-uncased": "#2a78d6",       # blue
    "microsoft/deberta-v3-base": "#eb6834",  # orange
    "intfloat/e5-large-v2": "#4a3aa7",    # violet
    "BAAI/bge-base-en-v1.5": "#2a9d57",   # green
}
BACKBONE_SHORT = {
    "bert-base-uncased": "BERT",
    "microsoft/deberta-v3-base": "DeBERTa-v3",
    "intfloat/e5-large-v2": "E5-large",
    "BAAI/bge-base-en-v1.5": "BGE-base",
}
STRATEGY_COLORS = {
    "professional_rewrite": "#2a78d6",   # blue
    "keyword_optimize": "#1baf7a",       # aqua
    "structural_reorganize": "#eda100",  # yellow
    "multi_pass": "#e34948",             # red
}
ATTACKER_ORDER = ["qwen", "llama", "mistral", "sonnet"]
STRATEGY_ORDER = ["professional_rewrite", "keyword_optimize",
                  "structural_reorganize", "multi_pass"]

# sequential (blue) and diverging (blue<->red, gray midpoint) for heatmaps
SEQ_BLUE = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#eef5fd", "#86b6ef", "#2a78d6", "#104281"])
DIVERGING = mpl.colors.LinearSegmentedColormap.from_list(
    "div_br", ["#184f95", "#6da7ec", "#f0efec", "#e66767", "#b02020"])
STATUS = {"good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b"}


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
        "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK, "figure.dpi": 110,
    })


def savefig(fig, name):
    """Save every figure as both PNG (slides) and PDF (LaTeX/print)."""
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    print(f"saved figures/{name}.png + .pdf")


# ---------------- loaders ----------------

def load_json(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def backbone_slugs():
    return {"bert-base-uncased": "bert-base-uncased",
            "microsoft/deberta-v3-base": "deberta-v3-base",
            "intfloat/e5-large-v2": "e5-large-v2"}


def backbone_slugs_all():
    """The three primary dual-encoders plus BGE-base (four encoders)."""
    d = backbone_slugs()
    d["BAAI/bge-base-en-v1.5"] = "bge-base-en-v1-5"
    return d


def parse_training_curves():
    """Extract (epoch, loss, val_f1, val_auroc) per backbone from the logs."""
    logs = {
        "bert-base-uncased": ROOT / "logs" / "phase2.log",   # bert lines
        "intfloat/e5-large-v2": ROOT / "logs" / "phase2.log",
        "microsoft/deberta-v3-base": ROOT / "logs" / "deberta_repair.log",
    }
    pat = re.compile(
        r"epoch (\d+): loss ([\d.]+) \| val F1 ([\d.]+) AUROC ([\d.]+)")
    # phase2.log holds bert then e5 sequentially; split on the backbone banner
    curves = {}
    # BERT trained in its own run -> captured to logs/bert_train.log
    bl = ROOT / "logs" / "bert_train.log"
    if bl.exists():
        rows = [(int(m[0]), float(m[1]), float(m[2]), float(m[3]))
                for m in pat.findall(bl.read_text(errors="ignore"))]
        if rows:
            curves["bert-base-uncased"] = pd.DataFrame(
                rows, columns=["epoch", "loss", "val_f1", "val_auroc"])
    p2 = (ROOT / "logs" / "phase2.log")
    text = p2.read_text(errors="ignore") if p2.exists() else ""
    blocks = re.split(r"Backbone (\S+)", text)
    # blocks: [pre, name1, body1, name2, body2, ...]
    for i in range(1, len(blocks) - 1, 2):
        name, body = blocks[i], blocks[i + 1]
        rows = [(int(m[0]), float(m[1]), float(m[2]), float(m[3]))
                for m in pat.findall(body)]
        if rows:
            curves[name] = pd.DataFrame(
                rows, columns=["epoch", "loss", "val_f1", "val_auroc"])
    # deberta from its own repair log
    dl = ROOT / "logs" / "deberta_repair.log"
    if dl.exists():
        rows = [(int(m[0]), float(m[1]), float(m[2]), float(m[3]))
                for m in pat.findall(dl.read_text(errors="ignore"))]
        if rows:
            curves["microsoft/deberta-v3-base"] = pd.DataFrame(
                rows, columns=["epoch", "loss", "val_f1", "val_auroc"])
    return curves


def load_embeddings(backbone_slug, set_name, ft=True):
    sub = f"{backbone_slug}_ft" if ft else backbone_slug
    p = DATA / "embeddings" / sub / f"{set_name}.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def gold_labels():
    frames = [pd.read_parquet(p) for p in sorted((DATA / "gold").glob("gold_*.parquet"))]
    g = pd.concat(frames, ignore_index=True)
    return g.set_index("pair_id")["label_gold"].astype(int)
