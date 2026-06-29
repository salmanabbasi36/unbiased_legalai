"""
Build BM25 indexes over CAIL criminal-only corpus.

Two separate indexes: precedents (train case chunks) and statutes (article refs from labels).
Uses pkuseg law tokenizer. Test set never indexed — hard assertion.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

# Script dir for imports
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parse_labels import labels_to_article_ids, parse_labels, tokenize_legal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def load_config(path: str | None = None) -> dict:
    if path is None:
        path = str(REPO_ROOT / "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_test_case_ids(test_path: str) -> set:
    ids = set()
    with open(test_path) as f:
        for line in f:
            try:
                obj = json.loads(line)
                ids.add(str(obj["case_id"]))
            except Exception:
                pass
    logger.info("Loaded %d test case IDs for leakage check", len(ids))
    return ids


def build_precedent_chunks(cfg: dict, test_ids: set) -> list:
    """
    Build chunk corpus from CAIL criminal train cases.
    Each case produces up to 2 chunks: fact_chunk and meta_chunk.

    Schema confirmed: {"case_id": str, "fact": str, "labels": [str, ...]}
    """
    chunks = []
    train_path = cfg["data"]["cail_train"]
    if not os.path.isabs(train_path):
        train_path = os.path.join(REPO_ROOT, train_path)

    with open(train_path) as f:
        for line_num, line in enumerate(f):
            try:
                case = json.loads(line)
            except json.JSONDecodeError:
                continue

            case_id = str(case["case_id"])
            assert case_id not in test_ids, (
                f"[FATAL] Test case {case_id} found in train file. Data contamination."
            )

            fact_text = case.get("fact", "").strip()
            labels = case.get("labels", [])
            article_ids = labels_to_article_ids(labels)

            if not fact_text:
                continue

            if len(fact_text) > 900:
                split_at = fact_text.rfind('。', 0, 900)
                if split_at == -1:
                    split_at = 900
                fact_parts = [fact_text[:split_at + 1], fact_text[split_at + 1:]]
            else:
                fact_parts = [fact_text]

            for i, part in enumerate(fact_parts):
                if part.strip():
                    chunks.append({
                        "chunk_id": f"{case_id}_fact_{i}",
                        "case_id": case_id,
                        "section": "fact",
                        "source": "precedent",
                        "text": part.strip(),
                        "article_ids": article_ids,
                        "labels": labels
                    })

            if article_ids:
                meta_text = "本案适用法条：" + "、".join(article_ids)
                chunks.append({
                    "chunk_id": f"{case_id}_meta",
                    "case_id": case_id,
                    "section": "meta",
                    "source": "precedent",
                    "text": meta_text,
                    "article_ids": article_ids,
                    "labels": labels
                })

    logger.info("Built %d precedent chunks from %d lines", len(chunks), line_num + 1)

    out_path = cfg["data"]["chunks_precedents"]
    if not os.path.isabs(out_path):
        out_path = os.path.join(REPO_ROOT, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    logger.info("Saved precedent chunks to %s", out_path)

    tokenized = [tokenize_legal(c["text"]) for c in chunks]
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(tokenized, k1=cfg["retrieval"]["bm25_k1"], b=cfg["retrieval"]["bm25_b"])
    bm25_path = cfg["indexes"]["bm25_precedents"]
    if not os.path.isabs(bm25_path):
        bm25_path = os.path.join(REPO_ROOT, bm25_path)
    os.makedirs(os.path.dirname(bm25_path), exist_ok=True)
    with open(bm25_path, 'wb') as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)
    logger.info("Saved BM25 precedent index to %s", bm25_path)

    return chunks


def build_statute_chunks(cfg: dict) -> list:
    """
    Extract all unique article references from CAIL criminal train labels.
    Label format: "中华人民共和国刑法||三百四十八" -> article_id: "刑法第348条"
    """
    seen_ids = set()
    chunks = []
    missing = []
    train_path = cfg["data"]["cail_train"]
    if not os.path.isabs(train_path):
        train_path = os.path.join(REPO_ROOT, train_path)

    with open(train_path) as f:
        for line in f:
            try:
                case = json.loads(line)
            except json.JSONDecodeError:
                continue
            for parsed in parse_labels(case.get("labels", [])):
                aid = parsed["article_id"]
                if aid not in seen_ids:
                    seen_ids.add(aid)
                    chunks.append({
                        "chunk_id": f"statute_{aid}",
                        "article_id": aid,
                        "law": parsed["law"],
                        "article_num": parsed["article_num"],
                        "source": "statute",
                        "text": f"{aid}（条文原文待补充）"
                    })
                    missing.append(aid)

    logger.info("Found %d unique statute references", len(chunks))

    miss_path = cfg["output"]["missing_articles"]
    if not os.path.isabs(miss_path):
        miss_path = os.path.join(REPO_ROOT, miss_path)
    os.makedirs(os.path.dirname(miss_path), exist_ok=True)
    with open(miss_path, 'w') as f:
        f.write('\n'.join(sorted(missing)))
    logger.info("All %d articles written to %s", len(missing), miss_path)

    out_path = cfg["data"]["chunks_statutes"]
    if not os.path.isabs(out_path):
        out_path = os.path.join(REPO_ROOT, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    logger.info("Saved statute chunks to %s", out_path)

    tokenized = [tokenize_legal(c["text"]) for c in chunks]
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(tokenized, k1=cfg["retrieval"]["bm25_k1"], b=cfg["retrieval"]["bm25_b"])
    bm25_path = cfg["indexes"]["bm25_statutes"]
    if not os.path.isabs(bm25_path):
        bm25_path = os.path.join(REPO_ROOT, bm25_path)
    with open(bm25_path, 'wb') as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)
    logger.info("Saved BM25 statute index to %s", bm25_path)

    return chunks


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument(
        "--corpus",
        choices=["precedents", "statutes", "both"],
        default="both",
        help="Which corpus to build. Run 'precedents' first, then 'statutes'."
    )
    parser.add_argument("--dry-run", action="store_true", help="Only list stale files and exit (no build, no delete)")
    args = parser.parse_args()

    set_seeds(RANDOM_SEED)
    cfg = load_config(args.config)

    test_path = cfg["data"]["cail_test"]
    if not os.path.isabs(test_path):
        test_path = os.path.join(REPO_ROOT, test_path)
    test_ids = load_test_case_ids(test_path)

    if args.dry_run:
        # STEP 2b: list stale files and print confirmation — do not delete
        stale = [
            ("data/processed/law_articles/law_articles.jsonl", "~148K lines, lawrefbook statutory data"),
            ("data/processed/law_chunks.jsonl", "~148K lines, lawrefbook chunks"),
            ("data/processed/bm25/bm25_chunks.pkl", "64MB, BM25 built from lawrefbook"),
        ]
        print("\nFILES TO DELETE (lawrefbook corpus — wrong domain, replaced by CAIL-criminal-only corpus):\n")
        for idx, (rel_path, desc) in enumerate(stale, 1):
            full = os.path.join(REPO_ROOT, rel_path)
            size = f" ({os.path.getsize(full) / 1e6:.1f} MB)" if os.path.exists(full) else " (missing)"
            print(f"  [{idx}] {rel_path}  {desc}{size}")
        print("\nThese will be replaced by:")
        print("  → data/processed/chunks_precedents.jsonl  (CAIL criminal train cases, chunked)")
        print("  → data/processed/chunks_statutes.jsonl    (articles extracted from CAIL labels)")
        print("  → indexes/bm25_precedents.pkl")
        print("  → indexes/bm25_statutes.pkl")
        print("\nConfirm deletion? (yes/no):")
        return 0

    if args.corpus in ("precedents", "both"):
        build_precedent_chunks(cfg, test_ids)
    if args.corpus in ("statutes", "both"):
        build_statute_chunks(cfg)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
