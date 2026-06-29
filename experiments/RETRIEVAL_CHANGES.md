# Retrieval Improvement Changes – Changelog

This document tracks all modifications made to improve retrieval performance.

**Baseline (before changes):**
- Dense-only: F1@20 ≈ 0.0329
- Hybrid: F1@20 ≈ 0.0331
- Rerank: F1@20 ≈ 0.0317

---

## Step 1: RRF Article-Level Scoring

**Files:** `scripts/eval_retrieval_chunks.py`, `scripts/eval_retrieval_hybrid.py`

**Change:** Replace `max(1/rank)` per article with RRF-style sum: `Σ 1/(k+rank)` over all chunks belonging to that article. This favors articles with multiple highly-ranked chunks.

**Chunk retrieval:** `retrieve_chunks_to_articles()` now accumulates `1/(rrf_k+rank)` per chunk.  
**Hybrid:** `hybrid_retrieve_articles()` now aggregates chunk RRF scores per article and sorts articles by score instead of "first occurrence".

**Before:**
```python
article_scores[article_id] = max(article_scores[article_id], 1.0 / rank)
```

**After:**
```python
# RRF: accumulate 1/(k+rank) for each chunk; articles with multiple good chunks score higher
article_scores[article_id] += 1.0 / (rrf_k + rank)
```

**Added:** `rrf_k` parameter (default 60, consistent with hybrid RRF).

---

## Step 2: Increase Reranker Candidate Pool

**File:** `scripts/eval_rerank.py`

**Change:** Increase `top_chunks` from 200 to 500 so the cross-encoder has more candidates to rerank. Also increased `dense_k` and `sparse_k` defaults to 500 to supply enough chunks.

**Before:** `--top_chunks` 200, `--dense_k` 200, `--sparse_k` 200  
**After:** `--top_chunks` 500, `--dense_k` 500, `--sparse_k` 500

---

## Step 3: GPU Usage

**Files:** `scripts/eval_retrieval_chunks.py`, `scripts/eval_retrieval_hybrid.py`, `scripts/eval_rerank.py`

**Changes:**
- Default `--device cuda` for all eval scripts
- Added `resolve_device(requested)` – uses CUDA when available and requested; otherwise falls back to CPU with a warning

---

## Step 4: BGE-M3 Native Hybrid (Deferred)

**Status:** Investigated. BGE-M3 at `/home/share/models/modelscope/BAAI/bge-m3` supports dense + sparse + multi-vector. Full native hybrid would require:
- Re-embed chunks with `return_sparse=True` (FlagEmbedding BGEM3Embedder)
- Build and maintain a sparse index (e.g. inverted index or Elasticsearch)
- Fuse dense + sparse at query time

Current setup uses dense from BGE-M3 + external BM25 (jieba). Deferred for future work.

---

## Models from /home/share

| Model | Path | Usage |
|-------|------|-------|
| BGE-M3 (embedding) | `/home/share/models/modelscope/BAAI/bge-m3` | Dense retrieval |
| BGE Reranker | `/home/share/models/modelscope/bge/bge-reranker-base` | Cross-encoder reranking |

---

## Post-Change Evaluation

Run after implementing (100 test queries for fair comparison):

```bash
# Dense (with RRF article scoring) - saves to experiments/retrieval_results/
python scripts/eval_retrieval_chunks.py --device cuda --chunk_k 100 --max_cases_test 100

# Hybrid (with RRF article scoring) - saves to experiments/hybrid_results/
python scripts/eval_retrieval_hybrid.py --device cuda --max_cases_test 100

# Rerank (top 500 chunks, BGE reranker from /home/share) - saves to experiments/rerank_results/
python scripts/eval_rerank.py --device cuda --max_queries 100
```

---

## Step 5: Dynamic Hybrid Weighting (E)

**File:** `scripts/eval_retrieval_hybrid.py`

**Change:** Entropy-based per-query RRF weights. Lower entropy (peaked scores) = higher confidence. `w_dense`, `w_sparse` computed from Shannon entropy of rank distributions. Use `--no_dynamic_weighting` to disable.

---

## Step 6: Query Expansion (F)

**Files:** `scripts/eval_retrieval_chunks.py`, `scripts/eval_retrieval_hybrid.py`, `scripts/eval_rerank.py`

**Change:** Append legal-domain terms to query: `法律法规 法律条款 司法解释 条文 规定`. Bridges vocabulary gap between case facts and law text. Use `--no_query_expansion` to disable.

---

## Step 7: Larger chunk_k (G)

**File:** `scripts/eval_retrieval_chunks.py`

**Change:** Default `chunk_k` from 100 to 500 for better recall. Pass `--chunk_k 100` to compare.

---

**Sanity check:** Chunk eval with RRF article scoring ran successfully; F1@20 showed improvement on small sample.
