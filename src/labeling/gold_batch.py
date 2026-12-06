"""STEPS 2 & 3(api) — LLM labels via the Anthropic Batch API (decisions D4, D16).

Two roles, same machinery (50% batch discount, cost cap, retry handling):

  gold    claude-sonnet-4-6 on gold_candidates (1,000)  -> data/gold/gold_1000.parquet
  silver  claude-haiku-4-5 on silver_pool / val_pairs / silver_eval
          -> data/silver/{pool}.parquet   (same output shape as silver_ollama.py,
             so everything downstream is agnostic to which backend produced it)

Usage:
  python -m src.labeling.gold_batch submit --watch                     # gold, 1,000
  python -m src.labeling.gold_batch submit --role silver --pool silver_pool --watch
  python -m src.labeling.gold_batch submit --role silver --pool val_pairs --watch
  python -m src.labeling.gold_batch submit --role silver --pool silver_eval --watch
  python -m src.labeling.gold_batch status [--role ... --pool ...]
  python -m src.labeling.gold_batch fetch  [--role ... --pool ...]

Each (role, pool) has its own cost projection, abort cap, batch-id file, and
retry list. Requires ANTHROPIC_API_KEY; no GPU needed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from src.common.prompts import SCREENING_SYSTEM, screening_prompt
from src.common.utils import ensure_dirs, load_config, parse_decision


class Role:
    """Resolves role-specific config: model, prices, paths, label column."""

    def __init__(self, role: str, pool: str, cfg: dict):
        self.name, self.pool, self.cfg = role, pool, cfg
        if role == "gold":
            g = cfg["gold"]
            self.model = g["model"]
            self.out_dir = Path(cfg["paths"]["gold_dir"])
            fname = "gold_1000.parquet" if pool == "gold_candidates" else f"gold_{pool}.parquet"
            self.out_file = self.out_dir / fname
            self.label_col, self.reason_col = "label_gold", "gold_reasoning"
            self.prices = g
        else:
            s = cfg["silver"]
            self.model = s["model_api"]
            self.out_dir = Path(cfg["paths"]["silver_dir"])
            self.out_file = self.out_dir / f"{pool}.parquet"
            self.label_col, self.reason_col = "label_silver", "silver_reasoning"
            self.prices = s
        self.max_tokens = self.prices["max_output_tokens"]
        self.temperature = self.prices["temperature"]
        self.batch_id_file = self.out_dir / f"{pool}_batch_id.txt"
        self.failures_file = self.out_dir / f"{pool}_parse_failures.json"
        self.pairs_file = Path(cfg["paths"]["pairs_dir"]) / f"{pool}.parquet"


def build_requests(df: pd.DataFrame, role: Role) -> list[Request]:
    # temperature: null in config omits the parameter entirely — required for
    # claude-sonnet-5, which rejects non-default sampling params with a 400.
    extra = {} if role.temperature is None else {"temperature": role.temperature}
    return [
        Request(
            custom_id=row.pair_id,
            params=MessageCreateParamsNonStreaming(
                model=role.model,
                max_tokens=role.max_tokens,
                system=SCREENING_SYSTEM,
                messages=[{
                    "role": "user",
                    "content": screening_prompt(row.jd_text, row.resume_text),
                }],
                **extra,
            ),
        )
        for row in df.itertuples()
    ]


def project_cost(client: anthropic.Anthropic, df: pd.DataFrame, role: Role) -> float:
    """Token-count a sample of real requests and extrapolate total batch cost."""
    sample = df.sample(n=min(10, len(df)), random_state=role.cfg["seed"])
    counts = []
    for row in sample.itertuples():
        resp = client.messages.count_tokens(
            model=role.model,
            system=SCREENING_SYSTEM,
            messages=[{"role": "user",
                       "content": screening_prompt(row.jd_text, row.resume_text)}],
        )
        counts.append(resp.input_tokens)
    mean_in = sum(counts) / len(counts)
    n = len(df)
    cost = (n * mean_in * role.prices["price_input_per_mtok"] / 1e6
            + n * role.max_tokens * role.prices["price_output_per_mtok"] / 1e6)
    cost *= role.prices["batch_discount"]
    print(f"[{role.name}/{role.pool}] projected cost: {n} requests x "
          f"~{mean_in:.0f} input tokens -> ${cost:.2f} "
          f"(batch-discounted, output at max_tokens ceiling)")
    return cost


def cmd_submit(args, role: Role):
    client = anthropic.Anthropic()
    df = pd.read_parquet(role.pairs_file)

    if args.retry:
        retry_ids = json.loads(role.failures_file.read_text())
        df = df[df.pair_id.isin(retry_ids)]
        print(f"Retrying {len(df)} previously unlabeled pairs")
    if args.limit:
        df = df.head(args.limit)

    cost = project_cost(client, df, role)
    if cost > role.prices["cost_cap_usd"] and not args.force:
        sys.exit(f"ABORT: projected ${cost:.2f} exceeds cap "
                 f"${role.prices['cost_cap_usd']:.2f}. Use --force to override.")

    batch = client.messages.batches.create(requests=build_requests(df, role))
    role.batch_id_file.write_text(batch.id)
    print(f"Submitted batch {batch.id} ({len(df)} requests). "
          f"Status: {batch.processing_status}")

    if args.watch:
        _watch(client, batch.id, role)


def _watch(client, batch_id, role: Role):
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        c = batch.request_counts
        print(f"  status={batch.processing_status} processing={c.processing} "
              f"succeeded={c.succeeded} errored={c.errored}")
        time.sleep(60)
    print("Batch ended; fetching results...")
    _fetch(client, batch_id, role)


def _fetch(client, batch_id, role: Role):
    pairs = pd.read_parquet(role.pairs_file).set_index("pair_id")

    labels, failures, errored = {}, [], []
    for result in client.messages.batches.results(batch_id):
        cid = result.custom_id
        if result.result.type != "succeeded":
            errored.append(cid)
            continue
        msg = result.result.message
        text = next((b.text for b in msg.content if b.type == "text"), "")
        decision, reasoning = parse_decision(text)
        if decision is None:
            failures.append(cid)
        else:
            labels[cid] = (decision, reasoning)

    print(f"Results: {len(labels)} labeled, {len(failures)} unparseable, "
          f"{len(errored)} errored")
    if failures or errored:
        role.failures_file.write_text(json.dumps(failures + errored))
        print(f"Unlabeled pair_ids saved; re-run: submit --role {role.name} "
              f"--pool {role.pool} --retry")

    def rows_for(ids):
        rows = pairs.loc[ids].copy()
        rows[role.label_col] = [labels[c][0] for c in ids]
        rows[role.reason_col] = [labels[c][1] for c in ids]
        return rows

    if role.out_file.exists():
        existing = pd.read_parquet(role.out_file).set_index("pair_id")
        updates = [c for c in labels if c in existing.index]
        additions = [c for c in labels if c not in existing.index]
        for cid in updates:
            existing.loc[cid, [role.label_col, role.reason_col]] = list(labels[cid])
        if additions:
            existing = pd.concat([existing, rows_for(additions)])
        merged = existing.reset_index()
    else:
        merged = rows_for(list(labels.keys())).reset_index()
    merged.to_parquet(role.out_file, index=False)

    agree = (merged[role.label_col] == merged.label_keyword).mean()
    balance = merged[role.label_col].mean()
    print(f"\nWrote {role.out_file} ({len(merged)} rows)")
    print(f"Keyword<->{role.name} agreement: {agree:.1%}  (goes in the write-up)")
    print(f"{role.name} class balance: {balance:.1%} fit")
    if role.name == "gold" and not 0.30 <= balance <= 0.70:
        print("WARNING: gold balance is skewed — consider labeling extra pairs "
              "from test_reserve before Step 4 subset selection.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--role", choices=["gold", "silver"], default="gold")
        p.add_argument("--pool", default=None,
                       help="pairs pool (default: gold_candidates for gold; "
                            "required for silver)")

    p_submit = sub.add_parser("submit")
    add_common(p_submit)
    p_submit.add_argument("--watch", action="store_true")
    p_submit.add_argument("--force", action="store_true")
    p_submit.add_argument("--retry", action="store_true")
    p_submit.add_argument("--limit", type=int, default=None)

    p_status = sub.add_parser("status")
    add_common(p_status)
    p_status.add_argument("batch_id", nargs="?", default=None)

    p_fetch = sub.add_parser("fetch")
    add_common(p_fetch)
    p_fetch.add_argument("batch_id", nargs="?", default=None)

    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)

    pool = args.pool or ("gold_candidates" if args.role == "gold" else None)
    if pool is None:
        sys.exit("--pool is required for --role silver "
                 "(silver_pool | val_pairs | silver_eval)")
    role = Role(args.role, pool, cfg)

    if args.cmd == "submit":
        cmd_submit(args, role)
        return

    batch_id = getattr(args, "batch_id", None) or role.batch_id_file.read_text().strip()
    client = anthropic.Anthropic()
    if args.cmd == "status":
        batch = client.messages.batches.retrieve(batch_id)
        c = batch.request_counts
        print(f"{batch_id}: {batch.processing_status} "
              f"(processing={c.processing} succeeded={c.succeeded} "
              f"errored={c.errored} expired={c.expired})")
    elif args.cmd == "fetch":
        _fetch(client, batch_id, role)


if __name__ == "__main__":
    main()
