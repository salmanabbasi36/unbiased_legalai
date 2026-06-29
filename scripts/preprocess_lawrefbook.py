"""
LawRefBook preprocessing: extract structured law articles from markdown.
Reads only from data/raw/lawrefbook/. Writes only to data/processed/.
No label or case data used. Deterministic.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

# Article boundary: 第 ... 条 (Chinese numeral or Arabic)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _skip_folder(folder_name: str) -> bool:
    """Skip 案例 (cases) and other non-legislation folders."""
    return folder_name == "案例"


def _law_name_from_content(content: str) -> str:
    """Extract law name from first # heading after <!-- INFO END -->."""
    lines = content.splitlines()
    info_end = None
    for i, line in enumerate(lines):
        if "<!-- INFO END -->" in line:
            info_end = i
            break
    start = (info_end + 1) if info_end is not None else 0
    for i in range(start, len(lines)):
        line = lines[i].strip()
        if line.startswith("# ") and len(line) > 2:
            return line.lstrip("# ").strip()
    return ""


def _law_name_from_stem(stem: str) -> str:
    """Fallback law name from filename stem, e.g. 公司法(2018-10-26) -> 公司法."""
    m = re.match(r"^(.+?)\(\d{4}-\d{2}-\d{2}\)$", stem)
    return m.group(1) if m else stem


def _extract_articles(content: str) -> list[tuple[str, str]]:
    """Return list of (article_id, text). Find all 第X条 and take text until next."""
    out: list[tuple[str, str]] = []
    lines = content.splitlines()
    start_idx = 0
    for i, line in enumerate(lines):
        if "<!-- INFO END -->" in line:
            start_idx = i + 1
            break
    body = "\n".join(lines[start_idx:])
    # Match 第...条 (Chinese or Arabic)
    pattern = re.compile(
        r"^(第(?:[一二三四五六七八九十百千零〇十二三四五六七八九十百千廿卅]+|\d+)条)\s*(.*)$",
        re.MULTILINE,
    )
    pos = 0
    for m in pattern.finditer(body):
        art_id = m.group(1)
        rest = m.group(2)
        # Text is rest of this match; next match will give the end of this article
        next_m = pattern.search(body, m.end())
        if next_m:
            text = (rest + "\n" + body[m.end() : next_m.start()]).strip()
        else:
            text = (rest + "\n" + body[m.end() :]).strip()
        out.append((art_id, text))
    return out


def _collect_md_files(lawrefbook_root: Path) -> list[Path]:
    """Collect .md files under lawrefbook, excluding ignored and 案例."""
    collected = []
    for path in lawrefbook_root.rglob("*.md"):
        try:
            rel = path.relative_to(lawrefbook_root)
        except ValueError:
            continue
        parts = rel.parts
        if not parts:
            continue
        if _skip_folder(parts[0]):
            continue
        # Optional: respect .lawignore (scripts, DLC, dot-prefix). For simplicity we skip only 案例.
        collected.append(path)
    return sorted(collected, key=lambda p: (p.relative_to(lawrefbook_root).as_posix(), p.name))


def process_lawrefbook(raw_root: Path, processed_root: Path) -> int:
    """Extract law articles and write law_articles.jsonl. Returns article count."""
    out_dir = processed_root / "law_articles"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "law_articles.jsonl"
    md_files = _collect_md_files(raw_root)
    total_articles = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in md_files:
            try:
                content = path.read_text(encoding="utf-8")
            except Exception as e:
                logger.warning("Skip %s: %s", path, e)
                continue
            rel = path.relative_to(raw_root)
            # law_id: stable id from path (no extension)
            law_id = rel.with_suffix("").as_posix()
            law_name = _law_name_from_content(content) or _law_name_from_stem(path.stem)
            articles = _extract_articles(content)
            for article_id, text in articles:
                obj = {
                    "law_id": law_id,
                    "law_name": law_name,
                    "article_id": article_id,
                    "text": text,
                }
                out.write(json.dumps(obj, ensure_ascii=False) + "\n")
                total_articles += 1
    logger.info("Wrote %s (%d articles from %d files)", out_path, total_articles, len(md_files))
    return total_articles


def run_lawrefbook(raw_base: Path | None = None, processed_base: Path | None = None) -> int:
    """Run LawRefBook preprocessing. Returns total article count."""
    repo = Path(__file__).resolve().parent.parent
    raw_root = (raw_base or repo) / "data" / "raw" / "lawrefbook"
    processed_root = (processed_base or repo) / "data" / "processed"
    return process_lawrefbook(raw_root, processed_root)
