"""STEP 3 — Silver labels via Ollama/qwen2.5:7b (task.md v2).

Labels three pools with the same screening prompt used for gold labels:
  silver_pool (5,000)  -> classifier training data
  val_pairs   (500)    -> early stopping
  silver_eval (1,000)  -> secondary evaluation set

Resumable: every completed row is flushed to a JSONL checkpoint immediately, so a
crash or requeue on the cluster costs minutes, not a restart. Re-running skips
completed pair_ids.

Run (background job on the GPU node, ~20-26h total):
  nohup python -m src.labeling.silver_ollama --pool silver_pool  > logs/silver_pool.log 2>&1 &
  python -m src.labeling.silver_ollama --pool val_pairs
  python -m src.labeling.silver_ollama --pool silver_eval

Ollama must be serving (ollama serve) with qwen2.5:7b pulled.
`num_ctx` is set from config (8192) — Ollama's default 2048 would silently
truncate the JD+resume prompt and corrupt the labels.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.common.prompts import SCREENING_SYSTEM, screening_prompt
from src.common.utils import JsonlCheckpoint, ensure_dirs, load_config, parse_decision


def ollama_chat(cfg: dict, prompt: str, retries: int = 3) -> str:
    s = cfg["silver"]
    payload = {
        "model": s["model"],
        "stream": False,
        "format": "json",  # constrains qwen to emit valid JSON
        "options": {"temperature": s["temperature"], "num_ctx": s["num_ctx"]},
        "messages": [
            {"role": "system", "content": SCREENING_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.post(f"{s['ollama_url']}/api/chat", json=payload, timeout=300)
            r.raise_for_status()
            return r.json()["message"]["content"]
        except (requests.RequestException, KeyError) as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Ollama call failed after {retries} attempts: {last_err}")


def check_ollama(cfg: dict):
    s = cfg["silver"]
    try:
        r = requests.get(f"{s['ollama_url']}/api/tags", timeout=10)
        r.raise_for_status()
    except requests.RequestException:
        sys.exit(f"Cannot reach Ollama at {s['ollama_url']} — is `ollama serve` running?")
    models = [m["name"] for m in r.json().get("models", [])]
    if not any(m.startswith(s["model"]) for m in models):
        sys.exit(f"Model {s['model']} not found in Ollama (have: {models}). "
                 f"Run: ollama pull {s['model']}")


def label_pool(pool: str, cfg: dict, limit: int | None):
    pairs_path = Path(cfg["paths"]["pairs_dir"]) / f"{pool}.parquet"
    df = pd.read_parquet(pairs_path)
    if limit:
        df = df.head(limit)

    silver_dir = Path(cfg["paths"]["silver_dir"])
    ckpt = JsonlCheckpoint(silver_dir / f"{pool}_checkpoint.jsonl")
    done = ckpt.done_keys()
    todo = df[~df.pair_id.isin(done)]
    print(f"[{pool}] {len(df)} pairs total, {len(done)} already done, "
          f"{len(todo)} remaining")

    start = time.time()
    n_parse_fail = 0
    try:
        for i, row in enumerate(tqdm(todo.itertuples(), total=len(todo), unit="pair")):
            raw = ollama_chat(cfg, screening_prompt(row.jd_text, row.resume_text))
            decision, reasoning = parse_decision(raw)
            if decision is None:
                n_parse_fail += 1
                decision = -1  # sentinel; filtered at finalize
            ckpt.append({"pair_id": row.pair_id, "label_silver": decision,
                         "silver_reasoning": reasoning})
    except KeyboardInterrupt:
        elapsed = time.time() - start
        print(f"\nInterrupted after {elapsed/3600:.1f}h — progress is checkpointed; "
              f"re-run the same command to resume.")
        return

    finalize(pool, cfg)
    if n_parse_fail:
        print(f"[{pool}] {n_parse_fail} unparseable replies (written as -1, "
              f"dropped at finalize; re-run to retry them)")


def finalize(pool: str, cfg: dict):
    """Merge checkpoint into the pool parquet -> data/silver/{pool}.parquet."""
    silver_dir = Path(cfg["paths"]["silver_dir"])
    ckpt = JsonlCheckpoint(silver_dir / f"{pool}_checkpoint.jsonl")
    records = [r for r in ckpt.load_records() if r.get("label_silver") in (0, 1)]
    if not records:
        print(f"[{pool}] nothing to finalize")
        return
    labels = pd.DataFrame(records)
    pairs = pd.read_parquet(Path(cfg["paths"]["pairs_dir"]) / f"{pool}.parquet")
    merged = pairs.merge(labels, on="pair_id", how="inner")
    out = silver_dir / f"{pool}.parquet"
    merged.to_parquet(out, index=False)
    agree = (merged.label_silver == merged.label_keyword).mean()
    print(f"[{pool}] wrote {out} ({len(merged)}/{len(pairs)} rows). "
          f"Keyword<->silver agreement: {agree:.1%}, "
          f"silver balance: {merged.label_silver.mean():.1%} fit")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--pool", required=True,
                    choices=["silver_pool", "val_pairs", "silver_eval"])
    ap.add_argument("--limit", type=int, default=None,
                    help="label only the first N pairs (smoke test)")
    ap.add_argument("--finalize-only", action="store_true",
                    help="just merge the existing checkpoint into a parquet")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    if args.finalize_only:
        finalize(args.pool, cfg)
        return
    check_ollama(cfg)
    label_pool(args.pool, cfg, args.limit)


if __name__ == "__main__":
    main()
