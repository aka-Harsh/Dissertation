"""Select the 250-pair manipulation subset (task.md Step 4, decision D6).

Draws from ALL gold-labeled test pairs (gold_1000 + any gold_test_reserve
top-up), stratified by label_gold as close to 50/50 as the labels allow. The
SAME 250 pairs are used by all four attackers so cross-model transfer is not
confounded by resume subset.

Run:  python -m src.attack.select_subset
Output: data/manipulated/manip_subset.parquet
"""

import argparse
from pathlib import Path

import pandas as pd

from src.common.utils import ensure_dirs, load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    rng = set_seed(cfg["seed"])

    gold_dir = Path(cfg["paths"]["gold_dir"])
    frames = [pd.read_parquet(p) for p in sorted(gold_dir.glob("gold_*.parquet"))]
    gold = pd.concat(frames, ignore_index=True)
    gold = gold.dropna(subset=["label_gold"])
    gold["label_gold"] = gold["label_gold"].astype(int)
    assert gold.pair_id.is_unique
    assert (gold.split == "test").all(), "manipulation subset must be test-split only"

    n_total = cfg["manipulation"]["subset_size"]
    n_per_class = n_total // 2
    fits = gold[gold.label_gold == 1]
    notfits = gold[gold.label_gold == 0]
    print(f"Gold-labeled pool: {len(gold)} pairs "
          f"({len(fits)} fit, {len(notfits)} not-fit)")

    n_fit = min(n_per_class, len(fits))
    n_notfit = n_total - n_fit
    subset = pd.concat([
        fits.sample(n=n_fit, random_state=cfg["seed"]),
        notfits.sample(n=n_notfit, random_state=cfg["seed"]),
    ]).sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)

    out = Path(cfg["paths"]["manipulated_dir"]) / "manip_subset.parquet"
    subset.to_parquet(out, index=False)
    print(f"Wrote {out}: {len(subset)} pairs "
          f"({subset.label_gold.mean():.1%} fit). "
          f"These same pairs go to ALL four attackers (D6).")
    if n_fit < n_per_class:
        print(f"NOTE: only {n_fit} fit pairs available (wanted {n_per_class}) — "
              f"consider a further test_reserve top-up.")


if __name__ == "__main__":
    main()
