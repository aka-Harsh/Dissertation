"""Second fidelity gate: flag manipulations that INJECTED the JD's primary keyword
(absent in the original resume, present in the manipulated one) — a signal of a
fact/domain change rather than a pure style rewrite. Updates each manipulation
parquet: adds `injected`, preserves the BERTScore flag as `excluded_bertscore`,
and sets `excluded = excluded_bertscore OR injected` so the diagnostics pick up the
cleaned set automatically.

Run:  python -m src.analysis.injection_filter            # data/manipulated
      python -m src.analysis.injection_filter --defense  # data/manipulated_defense
"""
import argparse
from pathlib import Path

import pandas as pd

from src.common.utils import load_config


def jd_keyword_map(cfg):
    """pair_id -> JD primary keyword, from the subset / defense pool."""
    sub = pd.read_parquet(Path(cfg["paths"]["manipulated_dir"]) / "manip_subset.parquet")
    m = dict(zip(sub.pair_id, sub.primary_keyword_jd))
    dp = pd.read_parquet(Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet")
    m.update(dict(zip(dp.pair_id, dp.primary_keyword_jd)))
    return m


def injected(row, kw_map):
    kj = str(kw_map.get(row.pair_id, "")).lower().strip()
    if len(kj) < 3:
        return False
    o = str(row.resume_text_original).lower()
    m = str(row.resume_text_manipulated).lower()
    return (kj not in o) and (kj in m)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--defense", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    kw = jd_keyword_map(cfg)

    d = Path(cfg["paths"]["manipulated_defense_dir" if args.defense else "manipulated_dir"])
    files = [p for p in sorted(d.glob("*.parquet")) if p.name != "manip_subset.parquet"]
    print(f"{'file':40s} {'n':>4} {'bertX':>6} {'inject':>7} {'clean':>6}")
    tot_n = tot_b = tot_i = tot_c = 0
    for p in files:
        df = pd.read_parquet(p)
        # preserve the original BERTScore exclusion once
        if "excluded_bertscore" not in df.columns:
            df["excluded_bertscore"] = df["excluded"] if "excluded" in df.columns else False
        df["injected"] = df.apply(lambda r: injected(r, kw), axis=1)
        df["excluded"] = df["excluded_bertscore"] | df["injected"]
        df.to_parquet(p, index=False)
        n = len(df); b = int(df.excluded_bertscore.sum()); i = int(df.injected.sum())
        clean = int((~df.excluded).sum())
        tot_n += n; tot_b += b; tot_i += i; tot_c += clean
        print(f"{p.name:40s} {n:4d} {b:6d} {i:7d} {clean:6d}")
    print(f"{'TOTAL':40s} {tot_n:4d} {tot_b:6d} {tot_i:7d} {tot_c:6d}")
    print(f"\nfact-injection removed an additional {tot_i} pairs "
          f"({tot_i/tot_n:.0%} of all); {tot_c} clean pairs remain.")


if __name__ == "__main__":
    main()
