"""STEP 4 — the API attacker (claude-sonnet-5) via the Batch API.

Two phases because multi_pass is sequential:
  phase 1: professional_rewrite + keyword_optimize + structural_reorganize
           for all subset pairs (3 x 250 = 750 requests, one batch)
  phase 2: multi_pass = keyword_optimize applied to phase 1's
           professional_rewrite outputs (250 requests, one batch)

Usage:
  python -m src.attack.generate_api run --watch      # both phases end-to-end
  python -m src.attack.generate_api status
Cost-capped (config: manipulation.api_cost_cap_usd). Results land as
data/manipulated/{strategy}_sonnet.parquet, same schema as the local attackers.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from src.attack.generate_local import clean_output
from src.attack.prompts import ATTACK_SYSTEM, attack_prompt
from src.common.utils import ensure_dirs, load_config

PHASE1_STRATEGIES = ["professional_rewrite", "keyword_optimize", "structural_reorganize"]
SLUG = "sonnet"


def make_request(m: dict, custom_id: str, prompt: str) -> Request:
    return Request(
        custom_id=custom_id,
        params=MessageCreateParamsNonStreaming(
            model=m["attacker_api"],
            max_tokens=m["api_max_output_tokens"],
            # sonnet-5 thinks by default and thinking counts against max_tokens;
            # a rewrite task needs the budget for the resume itself
            thinking={"type": "disabled"},
            system=ATTACK_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        ),
    )


def project_and_check(client, requests_list, m, force):
    # count tokens on a sample of the actual request prompts
    sample = requests_list[:: max(1, len(requests_list) // 8)][:8]
    counts = []
    for req in sample:
        resp = client.messages.count_tokens(
            model=m["attacker_api"], system=ATTACK_SYSTEM,
            messages=req["params"]["messages"])
        counts.append(resp.input_tokens)
    mean_in = sum(counts) / len(counts)
    n = len(requests_list)
    cost = (n * mean_in * m["api_price_input_per_mtok"] / 1e6
            + n * m["api_max_output_tokens"] * m["api_price_output_per_mtok"] / 1e6)
    cost *= m["api_batch_discount"]
    print(f"Projected cost: {n} requests x ~{mean_in:.0f} in-tokens -> ${cost:.2f}")
    if cost > m["api_cost_cap_usd"] and not force:
        sys.exit(f"ABORT: exceeds cap ${m['api_cost_cap_usd']:.2f} (--force to override)")


def watch(client, batch_id) -> None:
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            return
        c = b.request_counts
        print(f"  {batch_id}: processing={c.processing} succeeded={c.succeeded} "
              f"errored={c.errored}")
        time.sleep(60)


def collect(client, batch_id) -> dict[str, str]:
    out = {}
    for result in client.messages.batches.results(batch_id):
        if result.result.type != "succeeded":
            print(f"  errored: {result.custom_id} ({result.result.type})")
            continue
        msg = result.result.message
        text = next((b.text for b in msg.content if b.type == "text"), "")
        out[result.custom_id] = clean_output(text)
    return out


def finalize(df: pd.DataFrame, texts: dict, out_dir: Path, m: dict):
    base = df.set_index("pair_id")
    strategies = m["strategies"]
    for strat in strategies:
        rows = []
        for pair_id in base.index:
            text = texts.get(f"{pair_id}__{strat}")
            if not text or len(text) < 100:
                continue
            src = base.loc[pair_id]
            rows.append({
                "pair_id": pair_id, "attacker_model": m["attacker_api"],
                "strategy": strat, "jd_id": src.jd_id, "resume_id": src.resume_id,
                "jd_text": src.jd_text,
                "resume_text_original": src.resume_text,
                "resume_text_manipulated": text,
                "label_gold": src.get("label_gold"),
                "label_keyword": src.label_keyword,
            })
        out = out_dir / f"{strat}_{SLUG}.parquet"
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"  wrote {out} ({len(rows)}/{len(base)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--watch", action="store_true", default=True)
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--limit", type=int, default=None)
    sub.add_parser("status")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    m = cfg["manipulation"]
    out_dir = Path(cfg["paths"]["manipulated_dir"])
    id_file = out_dir / "sonnet_batch_ids.txt"
    client = anthropic.Anthropic()

    if args.cmd == "status":
        for line in id_file.read_text().splitlines():
            b = client.messages.batches.retrieve(line.strip())
            c = b.request_counts
            print(f"{line}: {b.processing_status} succeeded={c.succeeded} "
                  f"errored={c.errored} processing={c.processing}")
        return

    subset_path = out_dir / "manip_subset.parquet"
    if not subset_path.exists():
        sys.exit("manip_subset.parquet missing — run: python -m src.attack.select_subset")
    df = pd.read_parquet(subset_path)
    if args.limit:
        df = df.head(args.limit)

    # ---- phase 1 ----
    reqs = [make_request(m, f"{row.pair_id}__{s}",
                         attack_prompt(s, row.resume_text, row.jd_text))
            for s in PHASE1_STRATEGIES for row in df.itertuples()]
    project_and_check(client, reqs, m, args.force)
    b1 = client.messages.batches.create(requests=reqs)
    id_file.write_text(b1.id + "\n")
    print(f"Phase 1 submitted: {b1.id} ({len(reqs)} requests)")
    watch(client, b1.id)
    texts = collect(client, b1.id)
    print(f"Phase 1 collected: {len(texts)} outputs")

    # ---- phase 2: multi_pass on phase-1 professional_rewrite outputs ----
    reqs2 = []
    for row in df.itertuples():
        intermediate = texts.get(f"{row.pair_id}__professional_rewrite")
        if not intermediate:
            continue
        reqs2.append(make_request(
            m, f"{row.pair_id}__multi_pass",
            attack_prompt("keyword_optimize", intermediate, row.jd_text)))
    project_and_check(client, reqs2, m, args.force)
    b2 = client.messages.batches.create(requests=reqs2)
    id_file.write_text(b1.id + "\n" + b2.id + "\n")
    print(f"Phase 2 submitted: {b2.id} ({len(reqs2)} requests)")
    watch(client, b2.id)
    texts.update(collect(client, b2.id))

    finalize(df, texts, out_dir, m)


if __name__ == "__main__":
    main()
