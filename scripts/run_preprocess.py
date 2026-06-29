"""
Deterministic preprocessing pipeline for legal retrieval data.
- Reads ONLY from data/raw/
- Writes ONLY to data/processed/
- Never modifies raw files.
- No test data in preprocessing decisions; no labels used for law articles.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from preprocess_cail import run_cail
from preprocess_lawrefbook import run_lawrefbook

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = _REPO_ROOT
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def main() -> int:
    # Enforce paths
    if not RAW_DIR.is_dir():
        logger.error("Raw data directory not found: %s", RAW_DIR)
        return 1
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 1) CAIL
    cail_counts = run_cail(raw_base=REPO_ROOT, processed_base=REPO_ROOT)
    total_cases = sum(cail_counts.values())

    # 2) LawRefBook
    law_count = run_lawrefbook(raw_base=REPO_ROOT, processed_base=REPO_ROOT)

    # 3) Report
    report_lines = [
        "Preprocessing Report (Phase 1: Clean Data Preparation)",
        "=" * 50,
        "Guarantees: no test data in preprocessing; no label info for law articles; reproducible.",
        "",
        "CAIL splits (cases per split):",
    ]
    for key in sorted(cail_counts.keys()):
        report_lines.append(f"  {key}: {cail_counts[key]}")
    report_lines.append(f"  total cases: {total_cases}")
    report_lines.append("")
    report_lines.append(f"LawRefBook: {law_count} law articles extracted.")
    report_lines.append("")
    report_lines.append("Output: data/processed/cail_splits/{civil|criminal}/{train|dev|test}.jsonl")
    report_lines.append("        data/processed/law_articles/law_articles.jsonl")

    report_path = PROCESSED_DIR / "processing_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Report written to %s", report_path)
    print("\n".join(report_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
