"""STEP 4 post-processing — BERTScore fidelity filter (decision D12).

Computes BERTScore F1 between each original and manipulated resume. Pairs below
the threshold (config: manipulation.bertscore_threshold, 0.85) changed content
too much and are marked excluded=True; diagnostics must drop them. Exclusion
counts per (strategy x attacker) cell are reported and saved — they go in the
dissertation.

Run (after generation; needs torch + bert-score installed):
  python -m src.attack.bertscore_filter                 # data/manipulated
  python -m src.attack.bertscore_filter --defense       # data/manipulated_defense
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.utils import ensure_dirs, load_config


def score_file(path: Path, threshold: float, scorer) -> dict:
    df = pd.read_parquet(path)
    if "bertscore_f1" in df.columns and df["bertscore_f1"].notna().all():
        pass  # already scored (rerun after adding files is cheap)
    else:
        _, _, f1 = scorer(
            df["resume_text_manipulated"].tolist(),
            df["resume_text_original"].tolist(),
        )
        df["bertscore_f1"] = f1.numpy()
    df["excluded"] = df["bertscore_f1"] < threshold
    df.to_parquet(path, index=False)
    return {
        "file": path.name,
        "n": len(df),
        "excluded": int(df["excluded"].sum()),
        "mean_f1": float(df["bertscore_f1"].mean()),
        "min_f1": float(df["bertscore_f1"].min()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--defense", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)

    import torch
    from bert_score import score as bertscore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"BERTScore on {device}")

    def scorer(cands, refs):
        return bertscore(cands, refs, lang="en", batch_size=args.batch_size,
                         device=device, verbose=True)

    dir_key = "manipulated_defense_dir" if args.defense else "manipulated_dir"
    target = Path(cfg["paths"][dir_key])
    threshold = cfg["manipulation"]["bertscore_threshold"]

    files = [p for p in sorted(target.glob("*.parquet"))
             if p.name != "manip_subset.parquet"]
    if not files:
        raise SystemExit(f"no generation parquets in {target}")

    report = [score_file(p, threshold, scorer) for p in files]
    rep_df = pd.DataFrame(report)
    print(rep_df.to_string(index=False))
    out = target / "bertscore_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nThreshold {threshold}; report saved to {out}")
    total, excl = rep_df.n.sum(), rep_df.excluded.sum()
    print(f"TOTAL: {excl}/{total} excluded ({excl/total:.1%})")


if __name__ == "__main__":
    main()
