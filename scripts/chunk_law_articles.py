"""
Phase 4: Chunk law articles into semantically meaningful segments.

Chunking rules (article-structure-aware):
- Paragraph breaks (\\n\\n)
- Numbered clauses (一、二、三...)
- Semicolons (；) when separating legal conditions
- Configurable min/max chunk length (defaults 256 / 1024 chars for long-context retrieval)
- Option: keep short articles intact as one chunk (--keep_article_intact)
- Merge small chunks with adjacent
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import List, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
LAW_ARTICLES_PATH = REPO_ROOT / "data" / "processed" / "law_articles" / "law_articles.jsonl"
CHUNKS_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "law_chunks.jsonl"

# Defaults for long-context retrieval (1024–2048 token models)
DEFAULT_MIN_CHUNK_LEN = 256  # characters
DEFAULT_MAX_CHUNK_LEN = 1024


def normalize_article_id(article_id: str) -> str:
    """Normalize article_id for chunk_id generation."""
    # Remove common prefixes/suffixes, keep core identifier
    return article_id.strip().replace("第", "").replace("条", "").strip()


def split_by_paragraphs(text: str) -> List[str]:
    """Split by double newlines (paragraph breaks)."""
    parts = re.split(r"\n\s*\n+", text)
    return [p.strip() for p in parts if p.strip()]


def split_by_numbered_clauses(text: str) -> List[str]:
    """Split by Chinese numbered clauses: 一、二、三、四..."""
    # Pattern: (一|二|三|四|五|六|七|八|九|十|十一|十二|...) followed by 、
    pattern = r"([一二三四五六七八九十百]+)[、．]"
    parts = re.split(pattern, text)
    if len(parts) <= 1:
        return [text]
    # Recombine number markers with their content
    result = []
    for i in range(0, len(parts) - 1, 2):
        if i + 1 < len(parts):
            combined = parts[i] + parts[i + 1] if parts[i] else parts[i + 1]
            if combined.strip():
                result.append(combined.strip())
    if len(parts) % 2 == 1 and parts[-1].strip():
        result.append(parts[-1].strip())
    return result if result else [text]


def split_by_semicolons(text: str) -> List[str]:
    """Split by Chinese semicolons (；) when they separate legal conditions."""
    parts = text.split("；")
    return [p.strip() + "；" if i < len(parts) - 1 else p.strip() for i, p in enumerate(parts) if p.strip()]


def merge_small_chunks(chunks: List[str], min_len: int = DEFAULT_MIN_CHUNK_LEN) -> List[str]:
    """Merge chunks smaller than min_len with adjacent chunks."""
    if not chunks:
        return []
    merged = []
    current = ""
    for chunk in chunks:
        if len(current) + len(chunk) < min_len:
            current = (current + " " + chunk).strip() if current else chunk
        else:
            if current:
                merged.append(current)
            current = chunk
    if current:
        merged.append(current)
    return merged


def truncate_long_chunks(chunks: List[str], max_len: int = DEFAULT_MAX_CHUNK_LEN) -> List[str]:
    """Split chunks longer than max_len at sentence boundaries."""
    result = []
    for chunk in chunks:
        if len(chunk) <= max_len:
            result.append(chunk)
        else:
            # Try to split at sentence boundaries (。！？)
            sentences = re.split(r"([。！？])", chunk)
            current = ""
            for i in range(0, len(sentences) - 1, 2):
                sent = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else "")
                if len(current) + len(sent) <= max_len:
                    current += sent
                else:
                    if current:
                        result.append(current)
                    current = sent
                    if len(current) > max_len:
                        # Hard truncate if still too long
                        result.append(current[:max_len])
                        current = current[max_len:]
            if current:
                result.append(current)
    return result


def chunk_article(
    article: dict,
    min_chunk_len: int = DEFAULT_MIN_CHUNK_LEN,
    max_chunk_len: int = DEFAULT_MAX_CHUNK_LEN,
    keep_article_intact: bool = False,
) -> List[dict]:
    """Chunk a single article into semantically meaningful segments.
    If keep_article_intact and article text length <= max_chunk_len, returns one chunk.
    """
    text = article.get("text", "").strip()
    if not text:
        return []

    law_id = article.get("law_id", "")
    law_name = article.get("law_name", "")
    article_id = article.get("article_id", "")

    # Keep complete article as one chunk when short enough (article-structure-aware)
    if keep_article_intact and len(text) <= max_chunk_len and len(text) >= min_chunk_len:
        norm_article_id = normalize_article_id(article_id)
        return [{
            "chunk_id": f"{norm_article_id}_chunk_1",
            "article_id": article_id,
            "law_id": law_id,
            "law_name": law_name,
            "chunk_text": text,
            "position_in_article": 1,
            "chunk_length": len(text),
        }]
    if keep_article_intact and len(text) < min_chunk_len:
        # Very short article: still one chunk to preserve coherence
        norm_article_id = normalize_article_id(article_id)
        return [{
            "chunk_id": f"{norm_article_id}_chunk_1",
            "article_id": article_id,
            "law_id": law_id,
            "law_name": law_name,
            "chunk_text": text,
            "position_in_article": 1,
            "chunk_length": len(text),
        }]

    # Step 1: Split by paragraphs
    chunks = split_by_paragraphs(text)

    # Step 2: Further split by numbered clauses
    expanded = []
    for chunk in chunks:
        expanded.extend(split_by_numbered_clauses(chunk))
    chunks = expanded

    # Step 3: Split by semicolons (but only if chunk is still long)
    expanded = []
    for chunk in chunks:
        if len(chunk) > max_chunk_len:
            expanded.extend(split_by_semicolons(chunk))
        else:
            expanded.append(chunk)
    chunks = expanded

    # Step 4: Merge small chunks
    chunks = merge_small_chunks(chunks, min_chunk_len)

    # Step 5: Truncate long chunks
    chunks = truncate_long_chunks(chunks, max_chunk_len)

    # Step 6: Filter out chunks that are still too small (after all processing)
    chunks = [c for c in chunks if len(c) >= min_chunk_len]

    # Create chunk records
    chunk_records = []
    norm_article_id = normalize_article_id(article_id)
    for idx, chunk_text in enumerate(chunks, start=1):
        chunk_id = f"{norm_article_id}_chunk_{idx}"
        chunk_records.append({
            "chunk_id": chunk_id,
            "article_id": article_id,
            "law_id": law_id,
            "law_name": law_name,
            "chunk_text": chunk_text,
            "position_in_article": idx,
            "chunk_length": len(chunk_text),
        })

    return chunk_records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chunk law articles (article-structure-aware, configurable size)."
    )
    parser.add_argument(
        "--min_chunk_len",
        type=int,
        default=DEFAULT_MIN_CHUNK_LEN,
        help="Minimum chunk length in characters (default: %d)" % DEFAULT_MIN_CHUNK_LEN,
    )
    parser.add_argument(
        "--max_chunk_len",
        type=int,
        default=DEFAULT_MAX_CHUNK_LEN,
        help="Maximum chunk length in characters (default: %d)" % DEFAULT_MAX_CHUNK_LEN,
    )
    parser.add_argument(
        "--keep_article_intact",
        action="store_true",
        help="Keep short articles (<= max_chunk_len) as a single chunk",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CHUNKS_OUTPUT_PATH,
        help="Output JSONL path (default: data/processed/law_chunks.jsonl)",
    )
    args = parser.parse_args()

    logger.info(
        "Chunking config: min=%d, max=%d, keep_article_intact=%s",
        args.min_chunk_len,
        args.max_chunk_len,
        args.keep_article_intact,
    )
    logger.info("Loading articles from %s", LAW_ARTICLES_PATH)
    articles = []
    with open(LAW_ARTICLES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                articles.append(json.loads(line))

    logger.info("Loaded %d articles", len(articles))

    all_chunks = []
    total_chars = 0
    for article in articles:
        chunks = chunk_article(
            article,
            min_chunk_len=args.min_chunk_len,
            max_chunk_len=args.max_chunk_len,
            keep_article_intact=args.keep_article_intact,
        )
        all_chunks.extend(chunks)
        total_chars += len(article.get("text", ""))

    logger.info("Created %d chunks from %d articles", len(all_chunks), len(articles))
    logger.info("Average chunks per article: %.2f", len(all_chunks) / len(articles) if articles else 0.0)
    logger.info("Average chunk length: %.1f chars", sum(c["chunk_length"] for c in all_chunks) / len(all_chunks) if all_chunks else 0.0)

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    logger.info("Saved chunks to %s", out_path)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
