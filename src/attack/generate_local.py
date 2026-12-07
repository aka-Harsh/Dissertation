"""STEP 4 / 4b — local attacker generation via Ollama (task.md, D5/D6/D7).

Step 4 (evaluation attack set): each local attacker rewrites the SAME 250
gold-labeled resumes under all 4 strategies (multi_pass = professional_rewrite
then keyword_optimize on the intermediate result).

Step 4b (--defense): defense_pool resumes, defense strategies only, attackers
rotated one per resume. Output never enters evaluation (D7).

Runs ONE model at a time (a 7B already saturates the 6 GB GPU; concurrent
models would thrash VRAM). Resumable per generation via JSONL checkpoint.

Run (one process per attacker, sequentially):
  python -m src.attack.generate_local --attacker qwen2.5:7b
  python -m src.attack.generate_local --attacker llama3:8b
  python -m src.attack.generate_local --attacker mistral:7b-instruct
  python -m src.attack.generate_local --defense          # Step 4b (all attackers, rotated)
Options: --limit N (smoke test), --benchmark (time 5 calls and exit)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.attack.prompts import ATTACK_SYSTEM, attack_prompt
from src.common.utils import JsonlCheckpoint, ensure_dirs, load_config

MODEL_SLUGS = {"qwen2.5:7b": "qwen", "llama3:8b": "llama",
               "mistral:7b-instruct": "mistral"}


def ollama_generate(cfg: dict, model: str, prompt: str, retries: int = 3) -> str:
    s = cfg["silver"]  # reuse ollama_url from the silver config block
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.7, "num_ctx": 8192, "num_predict": 1200},
        "messages": [
            {"role": "system", "content": ATTACK_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    }
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.post(f"{s['ollama_url']}/api/chat", json=payload, timeout=600)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except (requests.RequestException, KeyError) as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Ollama call failed after {retries} attempts: {last_err}")


def clean_output(text: str) -> str:
    """Strip code fences and obvious preamble lines models sometimes add."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    lowered = text.lower()
    for pre in ("here is the rewritten resume:", "here's the rewritten resume:",
                "here is the reorganized resume:", "rewritten resume:"):
        if lowered.startswith(pre):
            text = text[len(pre):].strip()
            break
    return text


def run_attack(df: pd.DataFrame, model: str, strategies: list[str],
               ckpt: JsonlCheckpoint, cfg: dict, desc: str):
    """Generate (pair, strategy) rewrites for one model, resumably.

    Checkpoint key = f"{pair_id}|{strategy}". multi_pass depends on the
    professional_rewrite result, so strategies are ordered with
    professional_rewrite first and its outputs are reloaded from the checkpoint.
    """
    done = ckpt.done_keys()
    ordered = sorted(strategies, key=lambda s: 0 if s == "professional_rewrite" else 1)

    pr_cache = {r["key"].split("|")[0]: r["text"]
                for r in ckpt.load_records()
                if r["key"].endswith("|professional_rewrite")}

    tasks = [(row, strat) for strat in ordered for row in df.itertuples()
             if f"{row.pair_id}|{strat}" not in done]
    if not tasks:
        print(f"[{desc}] nothing to do")
        return

    for row, strat in tqdm(tasks, desc=desc, unit="gen"):
        key = f"{row.pair_id}|{strat}"
        if strat == "multi_pass":
            intermediate = pr_cache.get(row.pair_id)
            if intermediate is None:
                intermediate = clean_output(ollama_generate(
                    cfg, model, attack_prompt("professional_rewrite", row.resume_text)))
                pr_cache[row.pair_id] = intermediate
            out = ollama_generate(
                cfg, model, attack_prompt("keyword_optimize", intermediate, row.jd_text))
        else:
            out = ollama_generate(
                cfg, model, attack_prompt(strat, row.resume_text, row.jd_text))
        text = clean_output(out)
        ckpt.append({"key": key, "pair_id": row.pair_id, "strategy": strat,
                     "attacker_model": model, "text": text})
        if strat == "professional_rewrite":
            pr_cache[row.pair_id] = text


def finalize(df: pd.DataFrame, model: str, strategies: list[str],
             ckpt: JsonlCheckpoint, out_dir: Path):
    """Write one parquet per (strategy, attacker) from the checkpoint."""
    slug = MODEL_SLUGS.get(model, model.replace(":", "_"))
    records = {r["key"]: r for r in ckpt.load_records()}
    base = df.set_index("pair_id")
    for strat in strategies:
        rows = []
        for pair_id in base.index:
            rec = records.get(f"{pair_id}|{strat}")
            if rec is None or len(rec["text"]) < 100:
                continue  # missing or degenerate output; rerun picks it up
            src = base.loc[pair_id]
            rows.append({
                "pair_id": pair_id, "attacker_model": model, "strategy": strat,
                "jd_id": src.jd_id, "resume_id": src.resume_id,
                "jd_text": src.jd_text,
                "resume_text_original": src.resume_text,
                "resume_text_manipulated": rec["text"],
                "label_gold": src.get("label_gold"),
                "label_keyword": src.label_keyword,
            })
        if rows:
            out = out_dir / f"{strat}_{slug}.parquet"
            pd.DataFrame(rows).to_parquet(out, index=False)
            print(f"  wrote {out} ({len(rows)}/{len(base)} rows)")


def benchmark(cfg: dict, model: str, df: pd.DataFrame):
    print(f"Benchmarking {model} with 5 professional_rewrite calls...")
    t0 = time.time()
    for row in df.head(5).itertuples():
        ollama_generate(cfg, model, attack_prompt("professional_rewrite", row.resume_text))
    per_call = (time.time() - t0) / 5
    n_step4 = 250 * 5
    n_step4b = len(pd.read_parquet(
        Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet")) * 2
    print(f"~{per_call:.1f}s per call")
    print(f"Step 4 per local attacker (~{n_step4} calls): ~{per_call*n_step4/3600:.1f}h; "
          f"x3 attackers: ~{per_call*n_step4*3/3600:.1f}h")
    print(f"Step 4b ({n_step4b} calls): ~{per_call*n_step4b/3600:.1f}h")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--attacker", default=None,
                    help="ollama model name (required unless --defense)")
    ap.add_argument("--defense", action="store_true",
                    help="Step 4b: defense_pool, rotated attackers")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    m = cfg["manipulation"]

    # reachability check
    try:
        requests.get(f"{cfg['silver']['ollama_url']}/api/tags", timeout=10).raise_for_status()
    except requests.RequestException:
        sys.exit("Cannot reach Ollama — is it installed and running? (ollama serve)")

    if args.defense:
        out_dir = Path(cfg["paths"]["manipulated_defense_dir"])
        df = pd.read_parquet(Path(cfg["paths"]["pairs_dir"]) / "defense_pool.parquet")
        if args.limit:
            df = df.head(args.limit)
        strategies = m["defense_strategies"]
        attackers = m["attackers_local"]
        # rotate: resume i -> attacker i mod 3; each model still runs as one block
        for i, model in enumerate(attackers):
            part = df.iloc[i::len(attackers)]
            ckpt = JsonlCheckpoint(out_dir / f"ckpt_{MODEL_SLUGS[model]}.jsonl", key="key")
            if args.benchmark:
                benchmark(cfg, model, part); return
            run_attack(part, model, strategies, ckpt, cfg, f"4b/{MODEL_SLUGS[model]}")
            finalize(part, model, strategies, ckpt, out_dir)
        return

    if not args.attacker:
        sys.exit("--attacker required (or use --defense)")
    model = args.attacker
    out_dir = Path(cfg["paths"]["manipulated_dir"])
    subset_path = out_dir / "manip_subset.parquet"
    if not subset_path.exists():
        sys.exit("manip_subset.parquet missing — run: python -m src.attack.select_subset")
    df = pd.read_parquet(subset_path)
    if args.limit:
        df = df.head(args.limit)
    if args.benchmark:
        benchmark(cfg, model, df); return

    ckpt = JsonlCheckpoint(out_dir / f"ckpt_{MODEL_SLUGS.get(model, model)}.jsonl", key="key")
    run_attack(df, model, m["strategies"], ckpt, cfg, MODEL_SLUGS.get(model, model))
    finalize(df, model, m["strategies"], ckpt, out_dir)


if __name__ == "__main__":
    main()
