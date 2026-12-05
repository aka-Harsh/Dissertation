"""Shared helpers: config loading, seeding, robust JSON parsing, checkpointing."""

import json
import random
import re
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # resolve all paths relative to the project root
    for key, val in cfg["paths"].items():
        cfg["paths"][key] = str((PROJECT_ROOT / val).resolve())
    return cfg


def ensure_dirs(cfg: dict) -> None:
    for p in cfg["paths"].values():
        Path(p).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> random.Random:
    random.seed(seed)
    np.random.seed(seed)
    return random.Random(seed)


def truncate_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    # cut at the last whitespace before the limit to avoid mid-word truncation
    cut = text[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars * 0.8:
        cut = cut[:last_space]
    return cut + " [truncated]"


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_decision(raw: str):
    """Parse a labeler reply into (decision, reasoning) or (None, raw) on failure.

    Accepts strict JSON, JSON embedded in prose, and a bare 0/1 as a last resort.
    """
    if raw is None:
        return None, ""
    raw = raw.strip()
    for candidate in (raw, *(m.group(0) for m in [_JSON_RE.search(raw)] if m)):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and "decision" in obj:
            try:
                decision = int(obj["decision"])
            except (TypeError, ValueError):
                continue
            if decision in (0, 1):
                return decision, str(obj.get("reasoning", ""))
    if raw in ("0", "1"):
        return int(raw), ""
    return None, raw


class JsonlCheckpoint:
    """Append-only JSONL checkpoint so long labeling jobs are resumable per-row."""

    def __init__(self, path: str | Path, key: str = "pair_id"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key

    def done_keys(self) -> set:
        keys = set()
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        keys.add(json.loads(line)[self.key])
                    except (json.JSONDecodeError, KeyError):
                        continue
        return keys

    def append(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def load_records(self) -> list[dict]:
        records, seen = [], set()
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = rec.get(self.key)
                    if k not in seen:  # keep first occurrence, ignore dup retries
                        seen.add(k)
                        records.append(rec)
        return records
