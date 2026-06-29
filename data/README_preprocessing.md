# Data preprocessing (Phase 1)

## Guarantees

- **Read-only raw**: Scripts read only from `data/raw/` and never modify raw files.
- **Write-only processed**: All outputs go to `data/processed/`.
- **No leakage**: No test data used in preprocessing decisions; no label information used to filter law articles.
- **Reproducible**: Deterministic processing (no shuffle across splits; fixed logic).

## Setup

```bash
conda activate thesis
```

## Run pipeline

From repo root:

```bash
python scripts/run_preprocess.py
```

## Outputs

| Path | Description |
|------|-------------|
| `data/processed/cail_splits/civil/{train,dev,test}.jsonl` | CAIL civil cases: `case_id`, `fact`, `labels` |
| `data/processed/cail_splits/criminal/{train,dev,test}.jsonl` | CAIL criminal cases: same schema |
| `data/processed/law_articles/law_articles.jsonl` | LawRefBook articles: `law_id`, `law_name`, `article_id`, `text` |
| `data/processed/processing_report.txt` | Dataset statistics |

## Schema

**CAIL (per line)**  
`{"case_id": "<domain>_<split>_<idx>", "fact": "...", "labels": ["<law_title>||<article_ref>", ...]}`

**LawRefBook (per line)**  
`{"law_id": "<path_stem>", "law_name": "...", "article_id": "第X条", "text": "..."}`
