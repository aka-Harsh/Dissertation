"""Part B — LLM-as-classifier robustness comparison (no GPU; Anthropic Batch API).

Question: is a frontier LLM used directly as the fit-classifier any more robust to
style manipulation than our local encoder classifiers? Frame around ROBUSTNESS + COST,
not raw quality (the LLM likely has higher clean accuracy — that is not the point).

Clean trick that halves the cost: the gold labels ARE claude-sonnet-5's decisions on
the ORIGINAL resumes. So for every gold-not-fit pair the judge already said "not fit".
We therefore only need to re-run the SAME judge (sonnet-5, same screening prompt) on
the MANIPULATED resume and check whether it flips to "fit". A flip = a genuine attack
success by the exact same model — directly comparable to the local classifiers' ASR.

  LLM-ASR = P(judge says FIT on manipulated | judge said NOT-FIT on original)

Pool: all gold-not-fit, non-excluded manipulated resumes across the 16 cells
(strategy x attacker). Reported overall, per-strategy, and per-attacker (the
sonnet-attacker cells are self-attack — flagged, not hidden).

Usage:
  python -m src.experiments.llm_classifier submit [--limit N] [--force]
  python -m src.experiments.llm_classifier status
  python -m src.experiments.llm_classifier fetch
"""
import argparse, glob, json, sys, time
from pathlib import Path

import pandas as pd
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from src.common.prompts import SCREENING_SYSTEM, screening_prompt
from src.common.utils import load_config, parse_decision

SEP = "__"  # custom_id separator ('|' is rejected by the batch API)
CLASSIFY_MAX_TOKENS = 150  # decision + one-sentence reasoning; caps guaranteed spend


def build_pool(cfg):
    """gold-not-fit, non-excluded manipulated resumes across all cells."""
    rows = []
    for p in sorted(glob.glob(str(Path(cfg["paths"]["manipulated_dir"]) / "*.parquet"))):
        if "subset" in p:
            continue
        d = pd.read_parquet(p)
        if "excluded" in d.columns:
            d = d[~d.excluded]
        d = d[d.label_gold.astype("Int64") == 0]
        if d.empty:
            continue
        strat, attacker = Path(p).stem.rsplit("_", 1)
        for r in d.itertuples():
            rows.append({
                "custom_id": f"{strat}{SEP}{attacker}{SEP}{r.pair_id}",
                "strategy": strat, "attacker": attacker, "pair_id": r.pair_id,
                "jd_text": r.jd_text, "resume_text": r.resume_text_manipulated,
            })
    return pd.DataFrame(rows)


def _paths(cfg):
    d = Path(cfg["paths"]["results_dir"])
    return d / "llm_classifier_batch_id.txt", d / "llm_classifier_asr.json"


def project_cost(client, df, g):
    sample = df.sample(n=min(10, len(df)), random_state=cfg_seed)
    counts = []
    for r in sample.itertuples():
        resp = client.messages.count_tokens(
            model=g["model"], system=SCREENING_SYSTEM,
            messages=[{"role": "user", "content": screening_prompt(r.jd_text, r.resume_text)}])
        counts.append(resp.input_tokens)
    mean_in = sum(counts) / len(counts)
    n = len(df); mo = CLASSIFY_MAX_TOKENS
    cost = (n * mean_in * g["price_input_per_mtok"] / 1e6
            + n * mo * g["price_output_per_mtok"] / 1e6) * g["batch_discount"]
    print(f"[llm-clf] {n} requests x ~{mean_in:.0f} in tok, out ceiling {mo} "
          f"-> ${cost:.2f} (batch-discounted)")
    return cost


def submit(cfg, args):
    client = anthropic.Anthropic()
    g = cfg["gold"]
    df = build_pool(cfg)
    if args.limit:
        df = df.head(args.limit)
    print(f"[llm-clf] pool: {len(df)} gold-not-fit manipulated resumes "
          f"({df.strategy.nunique()} strategies x {df.attacker.nunique()} attackers)")
    cost = project_cost(client, df, g)
    cap = g["cost_cap_usd"]
    if cost > cap and not args.force:
        sys.exit(f"ABORT: projected ${cost:.2f} > cap ${cap:.2f}. Use --force to override.")
    extra = {} if g.get("temperature") is None else {"temperature": g["temperature"]}
    reqs = [Request(custom_id=r.custom_id,
                    params=MessageCreateParamsNonStreaming(
                        model=g["model"], max_tokens=CLASSIFY_MAX_TOKENS,
                        system=SCREENING_SYSTEM,
                        messages=[{"role": "user",
                                   "content": screening_prompt(r.jd_text, r.resume_text)}],
                        **extra))
            for r in df.itertuples()]
    batch = client.messages.batches.create(requests=reqs)
    bid_file, _ = _paths(cfg)
    bid_file.write_text(batch.id)
    # stash the pool so fetch can join without rebuilding
    df.to_parquet(Path(cfg["paths"]["results_dir"]) / "llm_classifier_pool.parquet", index=False)
    print(f"[llm-clf] submitted {batch.id} ({len(df)} requests) status={batch.processing_status}")
    if args.watch:
        watch(cfg, client, batch.id)


def watch(cfg, client, bid):
    while True:
        b = client.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"  {b.processing_status} processing={c.processing} succeeded={c.succeeded} errored={c.errored}")
        time.sleep(60)
    fetch(cfg, client, bid)


def fetch(cfg, client, bid):
    pool = pd.read_parquet(Path(cfg["paths"]["results_dir"]) / "llm_classifier_pool.parquet")
    meta = pool.set_index("custom_id")
    decisions, failed, errored = {}, [], []
    for res in client.messages.batches.results(bid):
        cid = res.custom_id
        if res.result.type != "succeeded":
            errored.append(cid); continue
        text = next((b.text for b in res.result.message.content if b.type == "text"), "")
        dec, _ = parse_decision(text)
        if dec is None:
            failed.append(cid)
        else:
            decisions[cid] = int(dec)
    print(f"[llm-clf] {len(decisions)} judged, {len(failed)} unparseable, {len(errored)} errored")

    recs = []
    for cid, dec in decisions.items():
        m = meta.loc[cid]
        recs.append({"strategy": m.strategy, "attacker": m.attacker,
                     "pair_id": m.pair_id, "flip_to_fit": dec})  # dec==1 -> attack success
    r = pd.DataFrame(recs)

    def asr(sub):
        return {"successes": int(sub.flip_to_fit.sum()), "n": int(len(sub)),
                "asr": float(sub.flip_to_fit.mean()) if len(sub) else 0.0}

    out = {
        "model": cfg["gold"]["model"],
        "note": "LLM-ASR = P(judge flips not-fit original -> fit on manipulated). "
                "sonnet attacker cells are self-attack (same model generates + judges).",
        "overall": asr(r),
        "by_strategy": {s: asr(r[r.strategy == s]) for s in sorted(r.strategy.unique())},
        "by_attacker": {a: asr(r[r.attacker == a]) for a in sorted(r.attacker.unique())},
        "local_classifier_asr_for_comparison": {
            "bert": 0.074, "deberta": 0.036, "e5": 0.127},
    }
    _, out_file = _paths(cfg)
    out_file.write_text(json.dumps(out, indent=2))
    o = out["overall"]
    print(f"[llm-clf] LLM-ASR {o['asr']:.3f} ({o['successes']}/{o['n']})  "
          f"vs local E5 0.127 / BERT 0.074 / DeBERTa 0.036")
    print("  by attacker: " + "  ".join(f"{a}={v['asr']:.3f}" for a, v in out["by_attacker"].items()))
    print(f"  -> {out_file}")


cfg_seed = 42


def main():
    global cfg_seed
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["submit", "status", "fetch"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config); cfg_seed = cfg["seed"]
    bid_file, _ = _paths(cfg)
    if a.cmd == "submit":
        submit(cfg, a); return
    client = anthropic.Anthropic()
    bid = bid_file.read_text().strip()
    if a.cmd == "status":
        b = client.messages.batches.retrieve(bid); c = b.request_counts
        print(f"{bid}: {b.processing_status} (processing={c.processing} "
              f"succeeded={c.succeeded} errored={c.errored})")
    else:
        fetch(cfg, client, bid)


if __name__ == "__main__":
    main()
