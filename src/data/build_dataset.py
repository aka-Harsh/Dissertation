"""STEP 1 — One-shot dataset extraction (task.md v2, decisions D1–D3).

Downloads the Djinni recruitment datasets, splits resume/JD ids 70/15/15 BEFORE
pairing, builds keyword-labeled pairs (with hard negatives), samples every pool the
project will ever need, and writes a split manifest. After this script the raw
corpus is no longer required.

Run:  python -m src.data.build_dataset            # full extraction
      python -m src.data.build_dataset --smoke    # tiny pools for pipeline testing
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from src.common.utils import ensure_dirs, load_config, set_seed, truncate_text

# Curated keyword families for hard negatives (D3). Keywords not listed simply
# never produce hard negatives — they fall back to random different-keyword.
KEYWORD_FAMILIES = {
    "backend": ["Java", "Python", "PHP", "Node.js", "Ruby", "Golang", "Scala",
                ".NET", "C++", "C", "Rust", "Elixir", "Erlang", "C#"],
    "frontend": ["JavaScript", "Markup", "Vue.js", "Angular", "React"],
    "mobile": ["Android", "iOS", "React Native", "Flutter", "Unity"],
    "qa": ["QA", "QA Automation"],
    "data": ["Data Science", "Data Analyst", "Data Engineer", "SQL",
             "Machine Learning", "Big Data", "ML"],
    "ops": ["DevOps", "Sysadmin", "Security", "SRE", "Embedded"],
    "management": ["Project Manager", "Product Manager", "Scrum Master",
                   "Agile Coach", "Lead", "Delivery Manager", "Product Owner"],
    "design": ["Design", "UI/UX", "Artist", "3D", "Graphic Design", "Illustrator"],
    "business": ["Sales", "Marketing", "SEO", "Business Analyst", "HR", "Recruiter",
                 "Support", "Copywriting", "Account Manager", "Business Development",
                 "Customer Service", "Technical Writing", "Marketing Analyst"],
}
KEYWORD_TO_FAMILY = {kw: fam for fam, kws in KEYWORD_FAMILIES.items() for kw in kws}


def _compose(*parts) -> str:
    return "\n\n".join(p.strip() for p in parts if p and str(p).strip())


def clean_jds(cfg: dict) -> pd.DataFrame:
    ds = load_dataset(cfg["dataset"]["jd_dataset"], split="train")
    df = ds.to_pandas()
    if "Long Description_lang" in df.columns:
        df = df[df["Long Description_lang"] == "en"]
    df = df.dropna(subset=["id", "Primary Keyword", "Long Description"])
    df = df.drop_duplicates(subset="id")
    header = ("POSITION: " + df["Position"].fillna("").astype(str).str.strip()
              + "\nEXPERIENCE REQUIRED: " + df["Exp Years"].fillna("not specified").astype(str))
    df["jd_text"] = header + "\n\n" + df["Long Description"].astype(str).str.strip()
    df["jd_text"] = df["jd_text"].map(
        lambda t: truncate_text(t, cfg["dataset"]["max_text_chars"]))
    df = df[df["jd_text"].str.len() >= cfg["dataset"]["min_text_chars"]]
    out = df[["id", "jd_text", "Primary Keyword"]].rename(
        columns={"id": "jd_id", "Primary Keyword": "primary_keyword"})
    return out.reset_index(drop=True)


def clean_resumes(cfg: dict) -> pd.DataFrame:
    ds = load_dataset(cfg["dataset"]["resume_dataset"], split="train")
    df = ds.to_pandas()
    if "CV_lang" in df.columns:
        df = df[df["CV_lang"] == "en"]
    df = df.dropna(subset=["id", "Primary Keyword"])
    df = df.drop_duplicates(subset="id")

    min_chars = cfg["dataset"]["min_text_chars"]

    def make_text(row):
        cv = str(row.get("CV") or "").strip()
        body = cv if len(cv) >= min_chars else _compose(
            row.get("Moreinfo"), row.get("Highlights"), row.get("Looking For"))
        pos = str(row.get("Position") or "").strip()
        exp = row.get("Experience Years")
        header = f"POSITION: {pos}" + (
            f"\nYEARS OF EXPERIENCE: {exp:g}" if pd.notna(exp) else "")
        return truncate_text(_compose(header, body), cfg["dataset"]["max_text_chars"])

    df["resume_text"] = df.apply(make_text, axis=1)
    df = df[df["resume_text"].str.len() >= min_chars]
    out = df[["id", "resume_text", "Primary Keyword"]].rename(
        columns={"id": "resume_id", "Primary Keyword": "primary_keyword"})
    return out.reset_index(drop=True)


def assign_splits(ids: list, fractions: dict, rng) -> dict:
    """Deterministically partition a list of ids into named splits."""
    ids = sorted(ids)  # sort first so the shuffle is reproducible regardless of input order
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * fractions["train"])
    n_val = int(n * fractions["val"])
    return {
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }


def build_pools_for_split(split: str, pool_specs: dict, resumes: pd.DataFrame,
                          jds: pd.DataFrame, cfg: dict, rng) -> list[dict]:
    """Build all pools of one split. Resumes are consumed without replacement across
    pools, so no resume appears in two pools of the same split. JDs may repeat up to
    jd_reuse_cap times per split."""
    hard_frac = cfg["pairing"]["hard_negative_fraction"]
    reuse_cap = cfg["dataset"]["jd_reuse_cap"]

    jd_rows = jds.to_dict("records")
    jd_by_kw = defaultdict(list)
    for row in jd_rows:
        jd_by_kw[row["primary_keyword"]].append(row)
    jd_use = Counter()
    keywords = list(jd_by_kw.keys())

    def pick_jd(keyword):
        candidates = [j for j in jd_by_kw.get(keyword, []) if jd_use[j["jd_id"]] < reuse_cap]
        if not candidates:
            return None
        jd = rng.choice(candidates)
        jd_use[jd["jd_id"]] += 1
        return jd

    def pick_negative_jd(resume_kw, want_hard):
        fam = KEYWORD_TO_FAMILY.get(resume_kw)
        if want_hard and fam:
            siblings = [k for k in KEYWORD_FAMILIES[fam]
                        if k != resume_kw and jd_by_kw.get(k)]
            rng.shuffle(siblings)
            for k in siblings:
                jd = pick_jd(k)
                if jd:
                    return jd, "hard"
        others = [k for k in keywords if k != resume_kw
                  and KEYWORD_TO_FAMILY.get(k) != fam]
        rng.shuffle(others)
        for k in others[:50]:
            jd = pick_jd(k)
            if jd:
                return jd, "random"
        return None, None

    resume_stream = resumes.to_dict("records")
    rng.shuffle(resume_stream)
    stream_pos = 0
    pairs = []

    for pool_name, spec in pool_specs.items():
        n_pos_target, n_total = spec["pos"], spec["n"]
        n_neg_target = n_total - n_pos_target
        n_hard_target = round(n_neg_target * hard_frac)
        made_pos = made_neg = made_hard = 0

        while (made_pos < n_pos_target or made_neg < n_neg_target):
            if stream_pos >= len(resume_stream):
                raise RuntimeError(
                    f"[{split}/{pool_name}] ran out of resumes "
                    f"(pos {made_pos}/{n_pos_target}, neg {made_neg}/{n_neg_target}). "
                    f"Reduce pool sizes or raise jd_reuse_cap.")
            resume = resume_stream[stream_pos]
            stream_pos += 1
            kw = resume["primary_keyword"]

            record = None
            if made_pos < n_pos_target:
                jd = pick_jd(kw)
                if jd is not None:
                    record = (jd, 1, "positive")
                    made_pos += 1
            if record is None and made_neg < n_neg_target:
                want_hard = made_hard < n_hard_target
                jd, neg_type = pick_negative_jd(kw, want_hard)
                if jd is not None:
                    record = (jd, 0, neg_type)
                    made_neg += 1
                    if neg_type == "hard":
                        made_hard += 1
            if record is None:
                continue  # resume unusable for what we still need; skip it

            jd, label, neg_type = record
            pairs.append({
                "pair_id": f"{resume['resume_id'][:8]}-{jd['jd_id'][:8]}-{len(pairs):05d}",
                "jd_id": jd["jd_id"],
                "resume_id": resume["resume_id"],
                "jd_text": jd["jd_text"],
                "resume_text": resume["resume_text"],
                "primary_keyword_jd": jd["primary_keyword"],
                "primary_keyword_resume": kw,
                "label_keyword": label,
                "negative_type": neg_type,
                "pool": pool_name,
                "split": split,
            })
        print(f"  [{split}/{pool_name}] {n_pos_target} pos + {made_neg} neg "
              f"({made_hard} hard) = {n_total} pairs")
    return pairs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny pools (~1/20th) for pipeline testing")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    rng = set_seed(cfg["seed"])

    if args.smoke:
        for spec in cfg["pools"].values():
            spec["n"] = max(20, spec["n"] // 20)
            spec["pos"] = max(10, spec["pos"] // 20)

    print("Loading and cleaning datasets...")
    jds = clean_jds(cfg)
    resumes = clean_resumes(cfg)
    print(f"  JDs: {len(jds)}  |  resumes: {len(resumes)}")
    print(f"  JD keywords: {jds['primary_keyword'].nunique()}, "
          f"resume keywords: {resumes['primary_keyword'].nunique()}")

    print("Assigning 70/15/15 splits by id (before any pairing)...")
    resume_splits = assign_splits(resumes["resume_id"].tolist(), cfg["splits"], rng)
    jd_splits = assign_splits(jds["jd_id"].tolist(), cfg["splits"], rng)

    pools_by_split = defaultdict(dict)
    for pool_name, spec in cfg["pools"].items():
        pools_by_split[spec["split"]][pool_name] = spec

    all_pairs = []
    for split, pool_specs in pools_by_split.items():
        r_ids = set(resume_splits[split])
        j_ids = set(jd_splits[split])
        r_df = resumes[resumes["resume_id"].isin(r_ids)]
        j_df = jds[jds["jd_id"].isin(j_ids)]
        print(f"Building pools for split '{split}' "
              f"({len(r_df)} resumes, {len(j_df)} JDs available)...")
        all_pairs.extend(build_pools_for_split(split, pool_specs, r_df, j_df, cfg, rng))

    pairs_df = pd.DataFrame(all_pairs)
    assert pairs_df["pair_id"].is_unique, "pair_id collision"
    # leakage audit: no resume or JD may appear in more than one split
    for col, splits_map in (("resume_id", resume_splits), ("jd_id", jd_splits)):
        seen = {}
        for split, ids in splits_map.items():
            for i in ids:
                assert i not in seen, f"{col} {i} in both {seen.get(i)} and {split}"
                seen[i] = split
    cross = pairs_df.groupby("resume_id")["split"].nunique()
    assert (cross == 1).all(), "a resume was paired in two splits"

    pairs_dir = Path(cfg["paths"]["pairs_dir"])
    written = {}
    for pool_name, group in pairs_df.groupby("pool"):
        out = pairs_dir / f"{pool_name}.parquet"
        group.reset_index(drop=True).to_parquet(out, index=False)
        written[pool_name] = {"path": str(out), "rows": len(group),
                              "sha256": sha256_file(out)}

    splits_dir = Path(cfg["paths"]["splits_dir"])
    pd.DataFrame([{"resume_id": i, "split": s} for s, ids in resume_splits.items()
                  for i in ids]).to_parquet(splits_dir / "resume_splits.parquet", index=False)
    pd.DataFrame([{"jd_id": i, "split": s} for s, ids in jd_splits.items()
                  for i in ids]).to_parquet(splits_dir / "jd_splits.parquet", index=False)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": cfg["seed"],
        "smoke": args.smoke,
        "split_fractions": cfg["splits"],
        "split_sizes": {
            "resumes": {k: len(v) for k, v in resume_splits.items()},
            "jds": {k: len(v) for k, v in jd_splits.items()},
        },
        "pools": written,
        "hard_negative_fraction": cfg["pairing"]["hard_negative_fraction"],
        "keyword_families": KEYWORD_FAMILIES,
        "source_datasets": [cfg["dataset"]["jd_dataset"], cfg["dataset"]["resume_dataset"]],
    }
    with open(splits_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone. Pools written:")
    for name, info in written.items():
        print(f"  {name}: {info['rows']} rows -> {info['path']}")
    print(f"Manifest: {splits_dir / 'manifest.json'}")
    print("Negative-type mix:",
          pairs_df[pairs_df.label_keyword == 0]["negative_type"].value_counts().to_dict())


if __name__ == "__main__":
    main()
