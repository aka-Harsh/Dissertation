"""Two new figures for the dissertation: the mechanism scatter and the architecture x
objective grid. Matches the existing figure style (src/figures/style.py)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src.figures import style as S
S.apply_style()

RETR = S.STATUS["critical"]; MLM = "#2b6cb0"

# ---------- Figure 1: mechanism scatter (uniformity vs entanglement) ----------
pts = [("BGE-base", -1.213, 0.413, "retrieval"),
       ("E5-large", -0.768, 0.261, "retrieval"),
       ("BERT",     -0.581, -0.013, "masked-LM"),
       ("DeBERTa",  -0.182, 0.057, "masked-LM")]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
for name, u, e, obj in pts:
    c = RETR if obj == "retrieval" else MLM
    ax.scatter(u, e, s=110, color=c, zorder=3, edgecolor="white", linewidth=1.2)
    up = name != "DeBERTa"
    ax.annotate(name, (u, e), xytext=(0, 11 if up else -16), textcoords="offset points",
                ha="center", fontsize=10, color=S.INK)
xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
m, b = np.polyfit(xs, ys, 1)
xx = np.linspace(xs.min() - 0.1, xs.max() + 0.1, 50)
ax.plot(xx, m * xx + b, "--", color=S.MUTED, lw=1.4, zorder=1)
ax.axhline(0, color=S.GRID, lw=1, zorder=0)
ax.set_xlabel(u"Uniformity  (more negative = more uniform)")
ax.set_ylabel(r"Entanglement  $\mathcal{E}$ (fine-tuned)")
ax.set_title(u"More uniform geometry, more entanglement" + "\n"
             r"(Spearman $\rho=-0.80$; retrieval red, masked-LM blue)",
             fontsize=10.5, loc="left")
ax.legend(handles=[Line2D([0], [0], marker='o', color='w', markerfacecolor=RETR, markersize=9, label='retrieval / contrastive'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor=MLM, markersize=9, label='masked-LM')],
          frameon=False, fontsize=9, loc="lower left")
S.savefig(fig, "m1_mechanism_scatter"); plt.close(fig)

# ---------- Figure 2: architecture x objective grid ----------
enc = ["BERT", "DeBERTa", "E5-large", "BGE-base"]
dual = [-0.013, 0.057, 0.261, 0.413]
cross = [0.775, 0.862, None, None]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
x = np.arange(len(enc)); w = 0.38
ax.bar(x - w / 2, dual, w, color=MLM, label="dual-encoder")
ax.bar(x + w / 2, [c if c is not None else 0 for c in cross], w, color=RETR, label="cross-encoder")
for i, c in enumerate(cross):
    if c is None:
        ax.text(x[i] + w / 2, 0.03, "n/a\n(OOD)", ha="center", va="bottom", fontsize=8, color=S.MUTED)
ax.axhline(0, color=S.INK, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(enc)
ax.set_ylabel(r"Entanglement  $\mathcal{E}$")
ax.set_title(u"Entanglement by architecture and pretraining objective" + "\n"
             u"(retrieval encoders entangle as dual; cross-attention surfaces it in all)",
             fontsize=10.5, loc="left")
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
ax.set_ylim(-0.15, 1.0)
S.savefig(fig, "m2_arch_objective_grid"); plt.close(fig)
print("done")
