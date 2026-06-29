# Legal RAG Upgrade Plan: Research-Backed Improvements

## 1. Current Pipeline (Concise)

```
Corpus (law_articles.jsonl) → Chunk (100–500 chars) → Embed (BGE-M3) → FAISS
                                                           ↓
Query (CAIL fact) → Embed → FAISS search (dense_k) ──┐
                → BM25 (jieba) → sparse_k ────────────┼→ RRF → Dedup → Top-N articles
                                                           ↓
Optional: Cross-encoder rerank (BGE reranker) → Dedup → Top-N
```

**Evaluation:** P@N, R@N, F1@N (macro); recall ceiling diagnostic.

---

## 2. Research-Aligned Improvements

### 2.1 Chunk Size and Overlap (LexGLUE / Long-Doc Best Practices)

| Change | Rationale | Action |
|--------|-----------|--------|
| **Overlap** | Reduces boundary effects; improves recall in legal spans (Chalkidis et al., 2021). | Add 10–20% token overlap between consecutive chunks in `chunk_law_articles.py`. |
| **Size sweep** | LexGLUE and similar benchmarks use 256–512 subword tokens. | Add config: `min_chunk_len`, `max_chunk_len`, `overlap_chars`; run ablations at 150, 300, 500 chars (and overlap 0 vs 50). |
| **Semantic boundaries** | Keep splitting by 段落/条款/；. | No change to split logic; only add overlap when merging/emitting. |

**Code:** Extend `chunk_law_articles.py` with `--overlap` and `--max_chunk_len`; write chunks to `data/processed/law_chunks_{config}.jsonl` for ablation.

### 2.2 Legal vs General Embeddings

| Model | Use Case | Note |
|-------|----------|------|
| **LegalBERT** (e.g. nlpaueb/legal-bert-base-uncased) | English legal (CFR, LexGLUE). | Use for U.S. Code / English corpus. |
| **BGE-M3** (current) | Multilingual; strong on Chinese. | Keep for CAIL/LawRefBook. |
| **Law-specific Chinese** | If available (e.g. thunlp/LegalBERT_ZH), compare to BGE-M3 on dev F1@20. | Ablation: same retrieval pipeline, swap embedding model only. |

**Protocol:** One embedding at a time; same chunk index, same RRF; report macro F1@20 and R@20.

### 2.3 Cross-Encoder Reranker

- **Already in place:** BGE reranker on top 500 chunks → dedup → top 20.
- **Improvement:** Ensure reranker receives **top 500** (or 1000) chunks; use **Legal-BERT / BGE reranker** (Chinese). No ground-truth at rerank time.
- **Ablation:** Hybrid only vs Hybrid + reranker (same 100 test queries).

### 2.4 Hybrid Score Weighting

- **Current:** RRF with optional entropy-based dynamic weights.
- **Normalization:** Before RRF, normalize dense and sparse score distributions to [0,1] per query, then apply RRF (or fixed α*dense + (1-α)*sparse) to avoid one modality dominating.
- **Ablation:** Fixed α ∈ {0.3, 0.5, 0.7} vs current RRF vs normalized RRF.

---

## 3. Step-by-Step Upgrade Plan

| Step | Task | Output |
|------|------|--------|
| 1 | Add chunk overlap and size CLI in `chunk_law_articles.py`. | `law_chunks_overlap50.jsonl`, config in `data/processed/`. |
| 2 | Re-embed with BGE-M3 (and optionally LegalBERT_ZH if added); build FAISS. | New index + id_mapping per config. |
| 3 | Run hybrid retrieval (dense_k=2000, sparse_k=2000, top_articles=200) with normalized RRF option. | `experiments/hybrid_results/` with recall curve. |
| 4 | Run reranker on top 500 chunks; output top 20 articles. | `experiments/rerank_results/`. |
| 5 | Run `eval_predictions_jsonl.py` on per_case JSONL. | Macro/micro P, R, F1@20 (and optional F1@50). |
| 6 | Ablation matrix: (embedding A/B) × (hybrid only / + reranker) × (chunk config 1/2). | Table: F1@20, R@20, p-value vs baseline. |

---

## 4. Experimental Comparison Protocol

### 4.1 Baselines

- **Baseline A:** Current pipeline (BGE-M3, chunk 100–500, no overlap, hybrid RRF, top 20).
- **Baseline B:** Same + cross-encoder reranker (top 500 → rerank → top 20).

### 4.2 Ablation Conditions

1. **Embedding:** BGE-M3 vs LegalBERT_ZH (or other legal Chinese), same chunks and RRF.
2. **Retrieval:** Dense-only vs Hybrid (dense + BM25 RRF) vs Hybrid + Reranker.
3. **Chunking:** (100–500, no overlap) vs (200–400, 50-char overlap).

### 4.3 Statistical Significance

- **Paired bootstrap** (e.g. 1000 resamples) on per-query F1@20 (or R@20): difference between system A and B; report 95% CI and p-value (two-tailed).
- **Script:** Optional in `eval_predictions_jsonl.py`: `--bootstrap 1000` to output CI and p-value vs a second JSONL.

### 4.4 Metrics to Report

- **Primary:** Macro F1@20, R@20, P@20.
- **Secondary:** Micro F1@20; R@50, R@100; recall ceiling (% queries with ≥1 gold in top 2000 chunks).

---

## 5. Evaluation Script Contract

**Input:** JSONL where each line has:

- `case_id`: str  
- `ground_truth`: list[str] (article IDs or normalized labels)  
- `predictions`: list[str] (retrieved/predicted article IDs, order = rank)

**Output:**

- Per-case P@k, R@k, F1@k (k configurable).
- Macro: average over cases (each case = one query).
- Micro: global TP, total retrieved, total relevant → P, R, F1.

**Optional:** Second JSONL (baseline) → bootstrap comparison and p-value.

---

## 6. Required Python Modules

```
# Existing
sentence-transformers>=2.2.0
faiss-cpu>=1.7.0
numpy>=1.24.0
torch>=2.0.0
rank_bm25
jieba
FlagEmbedding

# For evaluation script
scipy>=1.9.0   # optional: bootstrap / significance
```

---

## 7. File Layout (Modular)

```
scripts/
  chunk_law_articles.py      # + overlap, size CLI
  embed_chunks_multi_gpu.py  # unchanged; path from config
  eval_retrieval_hybrid.py   # + normalized RRF option
  eval_rerank.py             # already present
  eval_predictions_jsonl.py  # NEW: JSONL → P/R/F1 macro/micro (+ bootstrap)
experiments/
  hybrid_results/
  rerank_results/
  ablation/                  # optional: store per-run metrics JSON
docs/
  LEGAL_RAG_UPGRADE_PLAN.md  # this file
```

---

## 8. References (Short)

- **LexGLUE:** Chalkidis et al., “LexGLUE: A Benchmark for Legal Language Understanding in English,” ACL 2022.
- **LegalBERT:** Chalkidis et al., “LEGAL-BERT: The Muppets straight out of Law School,” EMNLP 2020.
- **RAG in legal:** Summary-augmented chunking (SAC), “Towards Reliable Retrieval in RAG Systems for Large Legal Datasets.”
- **Hybrid retrieval:** Entropy-based dynamic weighting (2024); RRF standard.

---

## 9. Quick Commands After Implementation

```bash
# Chunk with overlap (example)
python scripts/chunk_law_articles.py --overlap 50 --max_chunk_len 400

# Hybrid + recall curve
python scripts/eval_retrieval_hybrid.py --device cuda --max_cases_test 100

# Reranker
python scripts/eval_rerank.py --device cuda --max_queries 100

# Evaluate predictions JSONL (macro + micro F1)
python scripts/eval_predictions_jsonl.py \
  --input experiments/hybrid_results/per_case_results.jsonl \
  --ground_truth_key labels_article_ids \
  --predictions_key retrieved_articles \
  --k 20 50 \
  --filter_split test \
  --output experiments/hybrid_results/eval_metrics.json

# With baseline comparison and bootstrap
python scripts/eval_predictions_jsonl.py \
  --input experiments/rerank_results/per_case_results.jsonl \
  --baseline experiments/hybrid_results/per_case_results.jsonl \
  --baseline_predictions_key retrieved_articles \
  --bootstrap 1000 --filter_split test --k 20
```
