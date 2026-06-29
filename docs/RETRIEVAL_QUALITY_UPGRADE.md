# Retrieval Quality Upgrade: Chinese Legal RAG

**Goal:** Maximize F1 and Recall. No optimization for speed or GPU.  
**Constraints:** No direct HuggingFace/GitHub; use mirrors or local models.  
**Scope:** Dense encoder + chunking only; hybrid framework unchanged.

---

## 1. Baseline

- **Dense encoder:** BGE-M3 (`/home/share/models/modelscope/BAAI/bge-m3`), max_seq_length=512.
- **Chunking:** 100–500 **characters**, paragraph/clause/semicolon splits, no overlap.
- **Metrics:** F1@20 ≈ 0.035 (macro), recall ceiling limited by dense encoder.

---

## 2. Recommended Models (Chinese Legal / Strong Chinese)

### 2.1 Primary: BGE-M3 with Long Context (Immediate Upgrade)

- **Model:** Same BGE-M3; use **longer context** (1024–2048 tokens).
- **Why:** BGE-M3 supports up to 8192 tokens; current 512 truncates long chunks and queries. Longer context improves semantic coverage for legal articles.
- **Source:** Already local: `/home/share/models/modelscope/BAAI/bge-m3` (ModelScope-compatible).
- **Action:** Set `--max_seq_length 1024` (or 2048) in embedding and eval; align chunk size to ~1024–2048 **tokens** (~400–800 chars per chunk as target, with max_chunk_len up to 1500–2000 chars).

### 2.2 Optional: LawFormer (Chinese Legal Long-Document)

- **Model:** **thunlp/Lawformer** (Longformer-based, 4096 tokens, trained on 84GB Chinese legal data).
- **Use:** Dense encoder via mean-pooled embeddings (not a native SentenceTransformer).
- **Download (no direct HF):**
  - **Mirror:** `HF_ENDPOINT=https://hf-mirror.com` then `huggingface_hub.snapshot_download(repo_id="thunlp/Lawformer", local_dir="/path/to/Lawformer")`.
  - **ModelScope:** Check if `thunlp/Lawformer` or equivalent is on ModelScope; if yes, use `modelscope.hub.snapshot_download(...)`.
  - **Manual:** Download from a machine with HF access; copy folder to `/home/share/models/` or project `models/`.
- **Integration:** Use `encoder_type: "hf"` and the HF encoder wrapper (mean-pool + normalize) in `scripts/embedding_utils.py`; same interface as SentenceTransformer for `encode()`.

### 2.3 Alternatives (if available locally)

- **RoBERTa-wwm-ext (Chinese):** General Chinese; better than raw BERT for retrieval. Use as bi-encoder with mean pool if no legal model is available.
- **Legal-BERT-style Chinese:** Any model card that says “legal” + “Chinese” on ModelScope; prefer those trained on CAIL or judicial corpora.

---

## 3. Why These Models Outperform Baseline

| Factor | Baseline | Upgrade |
|--------|----------|--------|
| **Context length** | 512 tokens → truncation | 1024–2048 (BGE-M3) or 4096 (LawFormer) → full article segments |
| **Domain** | General multilingual (BGE-M3) | Same BGE-M3 but longer context; or legal-domain (LawFormer) |
| **Chunk granularity** | 100–500 chars, many tiny chunks | 256–1024+ chars, article-structure-aware, fewer fragments |
| **Semantic coherence** | Splits at semicolons only after clause split | Keep complete articles when short; split by 条/款/段落 |

---

## 4. Chunking Strategy (Article-Structure-Aware)

- **Target:** Larger chunks (≈512–2048 **tokens**). For Chinese, ~2 chars/token → **1024–4096 characters** max; we use **256–1024 chars** as safe default (expandable to 1024–2048 chars if model supports 2048+ tokens).
- **Rules:**
  1. Prefer **one chunk per article** if `len(article_text) <= max_chunk_len`.
  2. Otherwise: split by paragraph → numbered clauses (一、二、…) → semicolons; **merge** small segments to reach `min_chunk_len`; **truncate** only when segment > `max_chunk_len`.
  3. **No overlap** by default (optional overlap can be added later for ablations).
- **Config (CLI):** `--min_chunk_len`, `--max_chunk_len` (defaults: 256, 1024).

---

## 5. Implementation Plan (Step-by-Step)

| Step | Task | Command / Change |
|------|------|-------------------|
| 1 | **Chunking** | Run `chunk_law_articles.py --min_chunk_len 256 --max_chunk_len 1024`; optionally `--keep_article_intact` so articles shorter than max become one chunk. |
| 2 | **Rebuild BM25** | Rebuild BM25 on new `law_chunks.jsonl` (same script as before; ensure path points to new chunks). |
| 3 | **Re-embed (BGE-M3 long)** | `embed_chunks_multi_gpu.py --model_path /home/share/models/modelscope/BAAI/bge-m3 --max_seq_length 1024` (or 2048). Do **not** reuse old embeddings. |
| 4 | **Re-embed (LawFormer, optional)** | Download LawFormer via mirror → place in local dir → `embed_chunks_multi_gpu.py --model_path /path/to/Lawformer --encoder_type hf --max_seq_length 4096`. |
| 5 | **Build FAISS** | `build_chunk_faiss_index.py` (reads `law_chunk_embeddings.npy` + `law_chunk_metadata.json`; writes `law_chunk_index.faiss`, `law_chunk_id_mapping.json`, `law_chunk_index_config.json`). |
| 6 | **Run hybrid eval** | Unchanged: `eval_retrieval_hybrid.py`; it reads `model_path` and `encoder_type` from `law_chunk_index_config.json` and uses `embedding_utils.load_embedding_model()` so both SentenceTransformer and HF encoder work. |
| 7 | **Evaluation** | `eval_predictions_jsonl.py --k 20 50 100 200`; record Macro F1, Micro F1, Recall@200; compare to baseline. |

---

## 6. Configuration Summary

### Chunking

| Parameter | Old | New (recommended) |
|-----------|-----|--------------------|
| min_chunk_len | 100 chars | 256 chars |
| max_chunk_len | 500 chars | 1024 chars |
| keep_article_intact | N/A | If article ≤ max_chunk_len → 1 chunk |

### Embedding

| Parameter | Old | New |
|-----------|-----|-----|
| model_path | BGE-M3 (same) | BGE-M3 or LawFormer path |
| max_seq_length | 512 | 1024 or 2048 (BGE-M3) / 4096 (LawFormer) |
| encoder_type | (implicit ST) | `sentence_transformer` or `hf` |

### Index

- **Do not reuse old embeddings.** Re-run full pipeline: chunk → embed → FAISS → BM25 (on same chunks).

---

## 7. Mirror / Local Download (LawFormer)

```bash
# Option A: hf-mirror (when network allows)
export HF_ENDPOINT=https://hf-mirror.com
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='thunlp/Lawformer', local_dir='/home/share/models/thunlp/Lawformer', resume_download=True)
"
```

```python
# Option B: ModelScope (if model is available there)
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download('thunlp/Lawformer', cache_dir='/home/share/models/')
# Then point model_path to the cached directory.
```

---

## 8. Evaluation Protocol (Unchanged)

- **k:** 20, 50, 100, 200.
- **Metrics:** Macro F1, Micro F1, Recall@200.
- **Script:** `scripts/eval_predictions_jsonl.py` (no changes).
- **Compare:** New run vs baseline (same test split, same evaluation script).

---

## 9. Files Touched

| File | Change |
|------|--------|
| `scripts/chunk_law_articles.py` | CLI `--min_chunk_len`, `--max_chunk_len`, optional `--keep_article_intact`; article-intact logic. |
| `scripts/embedding_utils.py` | **New.** `load_embedding_model(model_path, device, encoder_type)`, HF encoder wrapper (mean-pool, normalize). |
| `scripts/embed_chunks_multi_gpu.py` | Use `embedding_utils`; `--max_seq_length`, `--encoder_type`; prefer `law_chunk_index_config.json` for model_path when no `--model_path`. |
| `scripts/build_chunk_faiss_index.py` | Persist `encoder_type` and `max_seq_length` in `law_chunk_index_config.json`. |
| `scripts/eval_retrieval_hybrid.py` | Load encoder via `embedding_utils.load_embedding_model()` using `encoder_type` from chunk index config; set `max_seq_length` from config. |

No change to: `eval_predictions_jsonl.py`, evaluation logic, or hybrid fusion formula.
