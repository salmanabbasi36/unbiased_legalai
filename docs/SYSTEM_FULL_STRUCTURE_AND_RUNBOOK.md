# Legal MAS Thesis System — Full Structure, Pipeline, and Runbook

## 1) System purpose

This repository implements a multi-agent legal reasoning system for Chinese criminal cases, with retrieval grounding and courtroom-role simulation.

Core goals:
- retrieve legally relevant statutes and precedents,
- simulate prosecutor/defense/judge interaction,
- evaluate outputs across ablation modes,
- compare system behavior and identify best-performing mode.

---

## 2) High-level architecture

End-to-end flow:
1. Data preprocessing and split preparation.
2. Chunking + embedding + index building.
3. Courtroom generation in four modes.
4. Prediction evaluation and fairness analysis.
5. Comparative plotting and thesis-ready outputs.

Logical pipeline:

raw data -> processed splits/chunks -> retrieval indexes -> courtroom outputs -> eval summary -> comparative figures

---

## 3) Project structure (what each area contains)

## Root
- `config.yaml`: central path/model/retrieval/output configuration.
- `environment.yml`, `requirements*.txt`: environment definitions.
- `courtroom_simulation.py`, `interactive_search.py`: top-level interactive/offline entry points.
- utility scripts for summary/visualization/checking.

## `data/`
- `raw/`: original corpora.
- `processed/`:
  - `cail_splits/criminal/{train,dev,test}.jsonl`
  - `cail_splits/civil/{train,dev,test}.jsonl` (present, but criminal pipeline excludes civil)
  - `chunks_precedents.jsonl`
  - `chunks_statutes.jsonl`
  - `embeddings/`, `bm25/` artifacts.

## `indexes/`
- `faiss_precedents.index` + `faiss_precedents_meta.jsonl`
- `faiss_statutes.index` + `faiss_statutes_meta.jsonl`
- BM25 pickles and backups.

## `scripts/`
- preprocessing, chunking, embedding, indexing, retrieval evaluation,
- courtroom mode runner,
- interactive courtroom,
- prediction evaluator,
- agents package.

## `outputs/`
- `courtroom_outputs.jsonl`: per-case generation outputs.
- `eval_results_summary.json`: aggregated mode metrics + fairness.
- `failed_outputs.jsonl`: failure records.

## `experiments/`
- retrieval/hybrid/rerank metrics and experiment artifacts.

## `docs/`
- evaluation notes, retrieval upgrade plans, this runbook.

---

## 4) Datasets in active use

From `config.yaml` (criminal-only pipeline):
- Train: `data/processed/cail_splits/criminal/train.jsonl` (~81,132)
- Dev: `data/processed/cail_splits/criminal/dev.jsonl` (~17,308)
- Test: `data/processed/cail_splits/criminal/test.jsonl` (~17,409)

Civil files exist but are intentionally excluded for this criminal legal task.

---

## 5) Models and resources

Configured model paths:
- Embedder: `/home/share/models/modelscope/BAAI/bge-m3`
- Reranker: `/home/share/models/modelscope/bge/bge-reranker-base`
- LLM (primary): `/home/share/models/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`
- LLM fallback: `/home/share/models/modelscope/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
- LLM alt fallback: `/home/share/models/modelscope/qwen/Qwen2.5-7B-Instruct`

Runtime behavior:
- GPU is checked dynamically.
- LLM path is selected by available VRAM.
- fallback logic handles loading failures.

---

## 6) Retrieval/index stack

Index artifacts configured in `config.yaml`:
- FAISS precedents: `indexes/faiss_precedents.index`
- FAISS statutes: `indexes/faiss_statutes.index`
- FAISS metadata JSONLs for both.
- BM25 precedents/statutes pickles.

Key retrieval config:
- `top_k_precedents: 50`
- `top_k_statutes: 20`
- `top_k_after_rerank: 30`
- BM25 + RRF parameters configured in `retrieval` section.

---

## 7) Script-to-output mapping

## Data prep / indexing
- `scripts/preprocess_cail.py`: prepares CAIL splits.
- `scripts/chunk_law_articles.py`: chunking logic for legal text.
- `scripts/embed_chunks_multi_gpu.py`: embedding generation.
- `scripts/build_chunk_faiss_index.py`: FAISS chunk index creation.
- `scripts/build_bm25_chunks.py`: BM25 index build.

## Retrieval evaluation
- `scripts/eval_retrieval.py`
- `scripts/eval_retrieval_chunks.py`
- `scripts/eval_retrieval_hybrid.py`
- `scripts/eval_rerank.py`

## Courtroom generation
- `scripts/run_courtroom_agents.py`
  - modes: `zero_shot`, `rag_only`, `agents_no_rag`, `full`
  - writes to `outputs/courtroom_outputs.jsonl`.

- `scripts/courtroom_interactive.py`
  - single-case terminal simulation with optional JSON output.

## Prediction evaluation
- `scripts/eval_predictions_jsonl.py`
  - computes macro/micro/citation/consistency/error metrics by mode,
  - computes fairness block,
  - writes `outputs/eval_results_summary.json`.

## New comparative visualization file (created now)
- `scripts/plot_mode_comparison.py`
  - reads `outputs/eval_results_summary.json`,
  - compares all modes,
  - outputs plots to `outputs/mode_visualizations/`.

---

## 8) Current comparative results (from `outputs/eval_results_summary.json`)

Mode snapshot:
- `zero_shot`: macro 0.0388, micro 0.0327, cite-P 0.0809, cite-R 0.0256
- `rag_only`: macro 0.2492, micro 0.2929, cite-P 0.6887, cite-R 0.2265
- `agents_no_rag`: macro 0.2078, micro 0.2514, cite-P 0.6251, cite-R 0.1961
- `full`: macro 0.2110, micro 0.5559, cite-P 0.7139, cite-R 0.5345

Fairness snapshot currently reports:
- side-balance bias = 0.9182 (strong prosecution-side skew)
- defense contribution rate = 0.0479

Interpretation:
- `full` is best on micro F1, citation precision, and citation recall in the current output.
- `rag_only` is strongest on macro F1 in this snapshot.
- fairness remains an active improvement area.

---

## 9) Why this system is stronger than single-agent baselines

Single-agent proxies here:
- `zero_shot` (judge only, no retrieval debate context)
- `rag_only` (retrieval context but no prosecutor-defense argument exchange)

Multi-agent variants:
- `agents_no_rag` (debate without retrieval)
- `full` (retrieval + debate + judge synthesis)

Evidence from current metrics:
- `full` micro F1 (0.5559) >> `rag_only` (0.2929) and `zero_shot` (0.0327)
- `full` citation recall (0.5345) >> `rag_only` (0.2265)
- `full` citation precision (0.7139) > `rag_only` (0.6887)

Practical takeaway:
- combining retrieval grounding with multi-agent argumentation yields stronger final article alignment than single-pass generation modes.

---

## 10) Requirements to run

## Software
- Python environment (conda recommended).
- Core dependencies from `requirements-embeddings.txt`:
  - sentence-transformers
  - torch
  - faiss-cpu/faiss-gpu
  - numpy
  - rank_bm25
  - jieba
- For the new plotting script: `matplotlib`

## Hardware
- CUDA-capable GPU strongly recommended for LLM + embedding + reranking.
- You can choose GPUs via `CUDA_VISIBLE_DEVICES`.

## Required assets
- model directories from `config.yaml` must exist,
- index files under `indexes/` must exist,
- courtroom outputs and eval summary should exist before plotting.

---

## 11) Reproducible run order

1. Activate environment.
2. Verify model/index paths in `config.yaml`.
3. Generate outputs for modes (if not already generated):
   - run `scripts/run_courtroom_agents.py` in each mode.
4. Evaluate mode outputs:
   - run `scripts/eval_predictions_jsonl.py --split test`.
5. Generate comparative figures:
   - run `python scripts/plot_mode_comparison.py`.

Generated files:
- `outputs/eval_results_summary.json`
- `outputs/mode_visualizations/mode_comparison_core_metrics.png`
- `outputs/mode_visualizations/mode_comparison_reliability.png`
- `outputs/mode_visualizations/mode_comparison_composite_ranking.png`
- `outputs/mode_visualizations/fairness_snapshot.png` (if fairness exists)

---

## 12) Notes for thesis writing

Recommended inclusion:
- all three comparative mode figures,
- fairness snapshot to transparently report limitations,
- short ablation explanation of the four modes,
- explicit statement that criminal split is used for this pipeline.

This keeps the thesis both strong on performance evidence and honest on current bias/consistency trade-offs.
