# Evaluation Guide

## Prediction JSONL format

Each line is a JSON object. Required keys (or aliases):

| Key | Aliases | Description |
|-----|---------|-------------|
| Ground truth | `ground_truth`, `labels_article_ids` | List of relevant article IDs |
| Predictions | `predictions`, `retrieved_articles` | Ordered list of retrieved/predicted article IDs |

Optional: `case_id`, `split` (use `--filter_split test` to evaluate only test).

## Running the evaluation script

```bash
python scripts/eval_predictions_jsonl.py --input <path_to_jsonl> \
  --ground_truth_key labels_article_ids \
  --predictions_key retrieved_articles \
  --k 20 50 \
  --output <path_to_metrics.json>
```

- **Macro:** Average of per-case P, R, F1 (each case weighted equally).
- **Micro:** Global TP / total retrieved (P), TP / total relevant (R), then F1.

## Bootstrap (statistical significance)

Compare system A vs baseline B on the same cases (aligned by `case_id` or row order):

```bash
python scripts/eval_predictions_jsonl.py \
  --input experiments/rerank_results/per_case_results.jsonl \
  --baseline experiments/hybrid_results/per_case_results.jsonl \
  --bootstrap 1000 --filter_split test --k 20
```

Output: delta F1 (A − B), 95% CI, two-tailed p-value.

## Pipeline metrics (existing)

- **Retrieval:** `scripts/eval_retrieval_hybrid.py` → P@N, R@N, F1@N, recall ceiling.
- **Reranker:** `scripts/eval_rerank.py` → same metrics on reranked top 20.
- **Upgrade plan:** See [LEGAL_RAG_UPGRADE_PLAN.md](LEGAL_RAG_UPGRADE_PLAN.md).
