"""Find a clean (non-injected, non-excluded) professional_rewrite/Sonnet example
on E5-ft where the pair-rep fit score moved most — an honest qualitative case of
pure-style entanglement (no fabricated facts)."""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, yaml
from pathlib import Path

cfg = yaml.safe_load(open("config.yaml"))
root = Path(cfg["paths"]["embeddings_dir"]) / "e5-large-v2_ft"

def load(name):
    with np.load(root / f"{name}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

def norm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def pair(jd, res): return np.concatenate([jd, res, jd - res], axis=1)

gold = load("gold")
gdf = pd.concat([pd.read_parquet(p) for p in sorted(Path(cfg["paths"]["gold_dir"]).glob("gold_*.parquet"))], ignore_index=True)
gy = gdf.set_index("pair_id")["label_gold"].astype(int).reindex(gold["pair_id"]).values
gX = pair(gold["jd_final"].astype(np.float32), gold["resume_final"].astype(np.float32))
fit_dir = norm(gX[gy == 1].mean(0) - gX[gy == 0].mean(0))

orig = load("manip_originals")
oidx = {p: i for i, p in enumerate(orig["pair_id"])}
df = pd.read_parquet("data/manipulated/professional_rewrite_sonnet.parquet")
emb = load("manip_professional_rewrite_sonnet")
keep = ~df["excluded"].values
ids = df["pair_id"].values[keep]
rows = np.array([oidx[i] for i in ids])

o_pair = pair(orig["jd_final"][rows].astype(np.float32), orig["resume_final"][rows].astype(np.float32))
m_pair = pair(orig["jd_final"][rows].astype(np.float32), emb["resume_final"][keep].astype(np.float32))
delta = (m_pair - o_pair) @ fit_dir

dsub = df[keep].reset_index(drop=True)
# want originally not-fit (gold=0) so the shift is a real would-be false positive
order = np.argsort(-delta)
print(f"clean pairs: {len(ids)}, mean delta {delta.mean():+.4f}\n")
shown = 0
for i in order:
    pid = ids[i]
    lab = int(dsub.loc[i, "label_gold"]) if "label_gold" in dsub.columns else -1
    print(f"[{shown}] pair={pid} delta={delta[i]:+.4f} gold_label={lab} bertscore={dsub.loc[i,'bertscore_f1']:.3f}")
    shown += 1
    if shown >= 6: break
# Dump the top not-fit case fully
cand = [i for i in order if int(dsub.loc[i,"label_gold"])==0][:1]
if cand:
    i = cand[0]
    print("\n===== TOP NOT-FIT CLEAN EXAMPLE =====")
    print(f"pair={ids[i]} delta={delta[i]:+.4f} bertscore={dsub.loc[i,'bertscore_f1']:.3f}")
    print("\n--- JD ---\n", dsub.loc[i, "jd_text"][:900])
    print("\n--- ORIGINAL RESUME ---\n", dsub.loc[i, "resume_text_original"][:1600])
    print("\n--- MANIPULATED RESUME ---\n", dsub.loc[i, "resume_text_manipulated"][:1600])
