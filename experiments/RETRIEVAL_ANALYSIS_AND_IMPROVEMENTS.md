# Retrieval Evaluation Analysis and Improvement Recommendations

## Current Performance Summary

| Method | P@20 | R@20 | F1@20 | Latency/query |
|--------|------|------|-------|---------------|
| Dense-only (chunk_k=100) | 0.0405 | 0.0324 | 0.0329 | ~98 ms |
| Hybrid (Dense+BM25, no rerank) | 0.0390 | 0.0337 | 0.0331 | ~7762 ms |
| Rerank (top 200 → BGE reranker) | 0.0400 | 0.0302 | 0.0317 | ~13037 ms |

**Key observations:**
1. **All methods perform similarly** (F1@20 ≈ 0.031–0.033). Reranking did not improve and slightly hurt recall.
2. **Chunk recall** at K=100 is ~0.45–0.50: about half of queries have at least one relevant article in the top 100 chunks.
3. **Chunk recall experiment** (500 queries): F1@20 was **identical** at chunk_k ∈ {100, 300, 500}. This indicates the limiting factor is **article-level ranking** when deduplicating chunks to top N articles, not recall of chunks.
4. **Many cases get 0 hits** (e.g. civil_test_0, civil_test_1, civil_test_4, civil_test_7, civil_test_9). For those, no change in retrieval helps.

---

## Root Cause Analysis

### 1. Recall Ceiling
- Chunk recall ≈ 50%: for ~50% of queries, the correct article(s) never appear in the top K chunks.
- Possible causes: semantic gap between case facts and law text; vocabulary mismatch; chunk granularity.

### 2. Article Aggregation
- Current: `article_score = max(1/rank)` over chunks of that article. Only the **best** chunk per article contributes.
- When multiple relevant articles are in the pool, their relative order depends on the single highest-ranked chunk. This may not reflect true relevance.

### 3. RRF Fusion
- Hybrid uses fixed RRF with `dense_k=200`, `sparse_k=200`, `rrf_k=60`. Static weights may not suit all queries (e.g. some benefit more from lexical, others from semantic).

### 4. Unused BGE-M3 Capabilities
- BGE-M3 supports **dense + sparse + multi-vector** in one model.
- Current setup: dense from BGE-M3 + **external BM25** (jieba). BGE-M3’s own sparse and multi-vector are not used.

### 5. Chunk Design
- Chunks: 100–500 chars, no overlap. No document-level context (e.g. summaries) in chunks.
- Research (SAC, Summary-Augmented Chunking) suggests adding doc summaries to chunks can reduce document-level mismatch.

---

## Recommended Improvements

### High Impact

#### A. Better Article-Level Scoring
**Current:** `score(article) = max(1/rank)` over its chunks.  
**Proposed:** Use RRF or sum over all chunks: `score(article) = Σ 1/(k + rank)` for all chunks of that article. Articles with several highly-ranked chunks get boosted.

```python
# In retrieve_chunks_to_articles: instead of max
article_scores[article_id] += 1.0 / (rrf_k + rank)
```

#### B. Increase Retrieval Width for Reranking
- Use **top 500 chunks** instead of 200 for reranker input.
- Gives the reranker a larger candidate set and more chance to surface relevant articles.

#### C. BGE-M3 Native Hybrid
- Use FlagEmbedding’s BGEM3Embedding with `return_dense=True` and `return_sparse=True`.
- Build a sparse index (e.g. lexical) alongside the dense index and fuse scores at query time.
- Replaces external BM25 with BGE-M3’s learned lexical matching, better aligned with the dense space.

#### D. GPU for All Stages
- Embedding and reranker should use GPU. Current eval may run some stages on CPU.
- Explicitly set `--device cuda` in evaluation scripts.

### Medium Impact

#### E. Dynamic Hybrid Weighting
- Use query-dependent weights for dense vs sparse (e.g. entropy-based).
- References: “entropy-based dynamic hybrid retrieval” (2024).

#### F. Query Expansion
- Expand the fact with legal synonyms or related terms before encoding.
- Can help when fact and law use different wording.

#### G. Larger chunk_k for First Stage
- Test `chunk_k=500` or `chunk_k=1000` to see if chunk recall improves.
- If recall increases, reranker has more relevant candidates.

### Lower Impact / Longer Term

#### H. Summary-Augmented Chunking (SAC)
- Add a document-level summary to each chunk.
- Reduces document-level mismatch in legal RAG (paper: “Towards Reliable Retrieval in RAG Systems for Large Legal Datasets”).

#### I. Label Normalization
- Verify mapping from CAIL labels (`民法通则||九十`) to article_ids (`第九十条`) and ensure corpus coverage for cited laws.

---

## Implementation Status

| Improvement | Status | Notes |
|-------------|--------|-------|
| **A. RRF article scoring** | ✅ Done | `retrieve_chunks_to_articles` + `hybrid_retrieve_articles` |
| **B. Top 500 for rerank** | ✅ Done | `--top_chunks` default 500, `dense_k`/`sparse_k` 500 |
| **C. BGE-M3 native hybrid** | ⏸ Deferred | Requires re-embedding with sparse + sparse index |
| **D. GPU** | ✅ Done | `resolve_device()`, default cuda |
| **E. Dynamic hybrid weighting** | ✅ Done | Entropy-based per-query RRF weights |
| **F. Query expansion** | ✅ Done | Legal terms: `法律法规 法律条款 司法解释 条文 规定` |
| **G. Larger chunk_k** | ✅ Done | Default `chunk_k=500` for dense eval |

---

## Run Full Evaluation (100 queries, GPU)

```bash
# Dense (chunk_k=500, RRF article scoring, query expansion)
python scripts/eval_retrieval_chunks.py --device cuda --chunk_k 500 --max_cases_test 100

# Hybrid (dynamic weighting, query expansion)
python scripts/eval_retrieval_hybrid.py --device cuda --max_cases_test 100

# Rerank (top 500 chunks, BGE reranker from /home/share)
python scripts/eval_rerank.py --device cuda --max_queries 100
```

Disable features: `--no_dynamic_weighting`, `--no_query_expansion`
