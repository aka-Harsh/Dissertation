import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
from sklearn.metrics import confusion_matrix
from src.common.utils import load_config
from src.train.train_baseline import slugify
from src.diagnostics.run_diagnostics import Cache
from src.defense.dual_stream import train_l3, ATTACKERS, ATT_IDX, DEVICE

cfg = load_config()
for bb in ["bert-base-uncased", "microsoft/deberta-v3-base", "intfloat/e5-large-v2"]:
    slug = slugify(bb); cache = Cache(cfg, slug)
    model, _ = train_l3(cfg, cache, slug, lam1=0.5, margin=1.0, lam_style=1.0, lam_adv=1.0)
    model.eval()
    ys, sp = [], []
    with torch.no_grad():
        for (strat, att), cell in cache.cells.items():
            if att not in ATT_IDX: continue
            _, m = cache.reps(cell)["pair"]
            x = torch.tensor(m).to(DEVICE)
            ys.append(np.full(len(m), ATT_IDX[att]))
            sp.append(model.style_head(model.style(x)).argmax(1).cpu().numpy())
    y = np.concatenate(ys); p = np.concatenate(sp)
    cm = confusion_matrix(y, p, labels=range(4))
    rec = cm.diagonal() / cm.sum(1)
    print(f"\n=== {slug}  (style-stream attacker-ID, held-out) overall acc {np.mean(y==p):.3f} ===")
    print("            predicted:  " + "  ".join(f"{a:>7}" for a in ATTACKERS))
    for i, a in enumerate(ATTACKERS):
        print(f"  true {a:8s} " + "  ".join(f"{cm[i,j]:7d}" for j in range(4)) + f"   recall {rec[i]:.2f}")
