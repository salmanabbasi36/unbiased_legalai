"""
CAIL preprocessing: convert train/dev/test JSON to JSONL.
Reads only from data/raw/, writes only to data/processed/.
No merging or shuffling across splits. Deterministic.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

# Reproducibility: no shuffle, deterministic case_id by index
DOMAINS = ("civil", "criminal")
SPLITS = ("train", "dev", "test")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _laws_to_labels(laws: list[Any]) -> list[str]:
    """Convert CAIL 'laws' structure to list of label strings. No label used for filtering."""
    labels: list[str] = []
    for item in laws:
        if not isinstance(item, list) or len(item) < 2:
            continue
        meta, art_ref = item[0], item[1]
        if isinstance(meta, dict) and "title" in meta and isinstance(art_ref, str):
            # One canonical form: "law_title||article_ref"
            labels.append(f"{meta['title']}||{art_ref}")
    return labels


def _load_cail_json(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list at {path}")
    return data


def process_cail_split(domain: str, split: str, raw_root: Path, processed_root: Path) -> int:
    """Process one CAIL split. Returns count of cases written."""
    raw_path = raw_root / domain / f"{split}.json"
    if not raw_path.exists():
        logger.warning("Missing %s", raw_path)
        return 0
    out_dir = processed_root / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}.jsonl"
    records = _load_cail_json(raw_path)
    count = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, rec in enumerate(records):
            fact = rec.get("fact")
            if fact is None or not isinstance(fact, str):
                continue
            laws = rec.get("laws") or []
            labels = _laws_to_labels(laws)
            case_id = f"{domain}_{split}_{idx}"
            obj = {"case_id": case_id, "fact": fact, "labels": labels}
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
            count += 1
    logger.info("Wrote %s -> %s (%d cases)", raw_path, out_path, count)
    return count


def run_cail(raw_base: Path | None = None, processed_base: Path | None = None) -> dict[str, int]:
    """Run CAIL preprocessing. Returns counts per split key (e.g. civil_train)."""
    repo = Path(__file__).resolve().parent.parent
    raw_root = (raw_base or repo) / "data" / "raw" / "cail"
    processed_root = (processed_base or repo) / "data" / "processed" / "cail_splits"
    counts: dict[str, int] = {}
    for domain in DOMAINS:
        for split in SPLITS:
            key = f"{domain}_{split}"
            counts[key] = process_cail_split(domain, split, raw_root, processed_root)
    return counts
