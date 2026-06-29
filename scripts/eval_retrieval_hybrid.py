"""
Hybrid retrieval evaluation: dual-index (precedents + statutes), RRF fusion, rerank, recall gate.

- Criminal dev only for gate. Test set never indexed.
- Loads config, both BM25 + FAISS indexes, embedder, reranker.
- Recall@50 on dev must pass threshold before running agent pipeline.

Multi-GPU: On kernel >= 5.5 use Accelerate:
  accelerate launch --multi_gpu scripts/eval_retrieval_hybrid.py --split dev --batch_size 64
On kernel < 5.5 (e.g. 5.4) Accelerate can hang; use built-in multi-GPU instead:
  python scripts/eval_retrieval_hybrid.py --split dev --batch_size 64 --num_gpus 4
"""
from __future__ import annotations

import json
import logging
import multiprocessing
import os
import pickle
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List

import numpy as np
import yaml


def _bm25_score_single(args):
    """Worker for parallel BM25 scoring. Must be at module level for Pool pickling."""
    query_tokens, bm25 = args
    return bm25.get_scores(query_tokens)


def _ensure_bm25_numpy(bm25) -> None:
    """Pre-convert BM25 array-like internals to numpy for faster scoring (skip dicts like idf)."""
    try:
        for attr in ("doc_len", "corpus_size", "avgdl"):
            if hasattr(bm25, attr):
                v = getattr(bm25, attr)
                if v is not None and not isinstance(v, np.ndarray) and not isinstance(v, dict):
                    setattr(bm25, attr, np.asarray(v))
    except Exception:
        pass

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from parse_labels import labels_to_article_ids, tokenize_legal

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def load_config(path: str | None = None) -> dict:
    if path is None:
        path = str(REPO_ROOT / "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


# ---------------------------------------------------------------------------
# Reranker (cross-encoder) — loaded once
# ---------------------------------------------------------------------------
_reranker = None


def get_reranker(cfg: dict, device: str | None = None):
    global _reranker
    dev = device or "cuda"
    if _reranker is None:
        import torch
        from sentence_transformers import CrossEncoder
        path = cfg["models"]["reranker"]
        assert torch.cuda.is_available(), "[FATAL] CUDA required for reranker."
        _reranker = CrossEncoder(path, device=dev, max_length=512)
        logger.info("Reranker loaded from %s on %s", path, dev)
    return _reranker


# Exposed for import by run_courtroom_agents (set after init_retrieval or main)
reranker = None


def rerank(query: str, candidates: List[dict], top_k: int = 30) -> List[dict]:
    if not candidates:
        return []
    cfg = load_config()
    r = get_reranker(cfg)
    pairs = [[query, c.get("text", "")] for c in candidates]
    scores = r.predict(pairs, show_progress_bar=False)
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


def rerank_batch(queries: List[str], candidates_per_query: List[List[dict]], top_k: int, rerank_batch_size: int = 64) -> List[List[dict]]:
    """Rerank multiple (query, candidates) in one go. Returns list of top_k per query."""
    cfg = load_config()
    r = get_reranker(cfg)
    all_pairs = []
    split_at = []  # indices where each query's pairs end
    for q, cands in zip(queries, candidates_per_query):
        for c in cands:
            all_pairs.append([q, c.get("text", "")])
        split_at.append(len(all_pairs))
    if not all_pairs:
        return [[] for _ in queries]
    scores = r.predict(all_pairs, batch_size=rerank_batch_size, show_progress_bar=False)
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    # Split scores back per query and rank
    start = 0
    out = []
    for i, cands in enumerate(candidates_per_query):
        end = split_at[i]
        sc = scores[start:end]
        start = end
        ranked = sorted(zip(sc, cands), key=lambda x: x[0], reverse=True)
        out.append([c for _, c in ranked[:top_k]])
    return out


# ---------------------------------------------------------------------------
# RRF and retrieve — depend on loaded indexes (set in main)
# ---------------------------------------------------------------------------
def rrf_fuse(list_a: List[dict], list_b: List[dict], c: int = 30) -> List[dict]:
    """Reciprocal Rank Fusion. c=30 tuned for legal domain."""
    scores = {}
    docs = {}
    for rank, doc in enumerate(list_a):
        cid = doc.get("chunk_id", id(doc))
        scores[cid] = scores.get(cid, 0) + 1.0 / (c + rank + 1)
        docs[cid] = doc
    for rank, doc in enumerate(list_b):
        cid = doc.get("chunk_id", id(doc))
        scores[cid] = scores.get(cid, 0) + 1.0 / (c + rank + 1)
        docs[cid] = doc
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"rrf_score": score, **docs[cid]} for cid, score in ranked]


# Module-level index refs (set in main so retrieve() can be imported by run_courtroom_agents)
prec_bm25 = None
prec_chunks = None
prec_faiss = None
prec_meta = None
stat_bm25 = None
stat_chunks = None
stat_faiss = None
stat_meta = None
_embed_model = None
_cfg = None
_faiss_gpu_res = None  # hold StandardGpuResources so GPU indexes stay valid


def retrieve(query_text: str, embed_model, cfg: dict, no_rerank: bool = False) -> List[dict]:
    """
    Query both indexes, fuse with RRF, rerank, return top_k_after_rerank.
    Uses module-level prec_* and stat_* when set (by main or by run_courtroom_agents after load).
    """
    global prec_bm25, prec_chunks, prec_faiss, prec_meta, stat_bm25, stat_chunks, stat_faiss, stat_meta

    # AUTO-INIT: if indexes not loaded (e.g. when imported by run_courtroom_agents), load now
    if prec_bm25 is None:
        _cfg_tmp = load_config()
        logger.info("[retrieve] Indexes not loaded — calling init_retrieval() automatically.")
        init_retrieval(_cfg_tmp, embed_model=embed_model)

    query_tokens = tokenize_legal(query_text)
    query_emb = embed_model.encode(
        [query_text], normalize_embeddings=True
    ).astype('float32')
    nq = np.linalg.norm(query_emb, axis=1, keepdims=True)
    nq[nq == 0] = 1.0
    query_emb = query_emb / nq

    top_k_prec = cfg["retrieval"]["top_k_precedents"]
    top_k_stat = cfg["retrieval"]["top_k_statutes"]
    c = cfg["retrieval"]["rrf_constant"]
    top_k_final = cfg["retrieval"]["top_k_after_rerank"]

    # BM25 precedents
    prec_bm25_scores = prec_bm25.get_scores(query_tokens)
    prec_bm25_top_idx = np.argsort(prec_bm25_scores)[-top_k_prec:][::-1]
    prec_bm25_res = [
        {**prec_chunks[i], "bm25_score": float(prec_bm25_scores[i])}
        for i in prec_bm25_top_idx
    ]

    # Dense precedents
    D, I = prec_faiss.search(query_emb, top_k_prec)
    prec_dense_res = [
        {**prec_meta[idx], "dense_score": float(D[0][rank])}
        for rank, idx in enumerate(I[0]) if idx >= 0
    ]

    # BM25 statutes
    stat_bm25_scores = stat_bm25.get_scores(query_tokens)
    stat_bm25_top_idx = np.argsort(stat_bm25_scores)[-top_k_stat:][::-1]
    stat_bm25_res = [
        {**stat_chunks[i], "bm25_score": float(stat_bm25_scores[i])}
        for i in stat_bm25_top_idx
    ]

    # Dense statutes
    D2, I2 = stat_faiss.search(query_emb, top_k_stat)
    stat_dense_res = [
        {**stat_meta[idx], "dense_score": float(D2[0][rank])}
        for rank, idx in enumerate(I2[0]) if idx >= 0
    ]

    precedents_fused = rrf_fuse(prec_bm25_res, prec_dense_res, c=c)[:top_k_prec]
    statutes_fused = rrf_fuse(stat_bm25_res, stat_dense_res, c=c)[:top_k_stat]
    combined = precedents_fused + statutes_fused
    if no_rerank:
        return combined[:top_k_final]
    return rerank(query_text, combined, top_k=top_k_final)


def retrieve_batch(
    query_texts: List[str],
    embed_model,
    cfg: dict,
    rerank_batch_size: int = 64,
    no_rerank: bool = False,
) -> List[List[dict]]:
    """
    Batch retrieval: encode all queries at once, batch FAISS search, per-query BM25, batch rerank.
    Returns list of top_k_after_rerank per query (same order as query_texts).
    """
    global prec_bm25, prec_chunks, prec_faiss, prec_meta, stat_bm25, stat_chunks, stat_faiss, stat_meta

    # AUTO-INIT: if indexes not loaded, load now
    if prec_bm25 is None:
        _cfg_tmp = load_config()
        logger.info("[retrieve_batch] Indexes not loaded — calling init_retrieval() automatically.")
        init_retrieval(_cfg_tmp)

    if not query_texts:
        return []

    top_k_prec = cfg["retrieval"]["top_k_precedents"]
    top_k_stat = cfg["retrieval"]["top_k_statutes"]
    c = cfg["retrieval"]["rrf_constant"]
    top_k_final = cfg["retrieval"]["top_k_after_rerank"]

    # Batch encode
    query_embs = embed_model.encode(
        query_texts,
        batch_size=min(128, len(query_texts)),
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    nq = np.linalg.norm(query_embs, axis=1, keepdims=True)
    nq[nq == 0] = 1.0
    query_embs = query_embs / nq

    # Batch FAISS
    D_prec, I_prec = prec_faiss.search(query_embs, top_k_prec)
    D_stat, I_stat = stat_faiss.search(query_embs, top_k_stat)

    # Tokenize all queries once
    batch_query_tokens = [tokenize_legal(query_texts[b]) for b in range(len(query_texts))]
    # Parallel BM25 scoring across CPU cores (spawn avoids CUDA/fork issues)
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=cpu_count()) as pool:
        prec_batch_scores = pool.map(
            _bm25_score_single,
            [(t, prec_bm25) for t in batch_query_tokens],
        )
        stat_batch_scores = pool.map(
            _bm25_score_single,
            [(t, stat_bm25) for t in batch_query_tokens],
        )

    # Per-query: RRF + build combined list (using precomputed BM25 scores)
    candidates_per_query = []
    for b in range(len(query_texts)):
        prec_bm25_scores = np.asarray(prec_batch_scores[b])
        prec_bm25_top_idx = np.argsort(prec_bm25_scores)[-top_k_prec:][::-1]
        prec_bm25_res = [
            {**prec_chunks[i], "bm25_score": float(prec_bm25_scores[i])}
            for i in prec_bm25_top_idx
        ]
        prec_dense_res = [
            {**prec_meta[int(idx)], "dense_score": float(D_prec[b][r])}
            for r, idx in enumerate(I_prec[b]) if idx >= 0
        ]
        stat_bm25_scores = np.asarray(stat_batch_scores[b])
        stat_bm25_top_idx = np.argsort(stat_bm25_scores)[-top_k_stat:][::-1]
        stat_bm25_res = [
            {**stat_chunks[i], "bm25_score": float(stat_bm25_scores[i])}
            for i in stat_bm25_top_idx
        ]
        stat_dense_res = [
            {**stat_meta[int(idx)], "dense_score": float(D_stat[b][r])}
            for r, idx in enumerate(I_stat[b]) if idx >= 0
        ]
        precedents_fused = rrf_fuse(prec_bm25_res, prec_dense_res, c=c)[:top_k_prec]
        statutes_fused = rrf_fuse(stat_bm25_res, stat_dense_res, c=c)[:top_k_stat]
        combined = precedents_fused + statutes_fused
        candidates_per_query.append(combined)

    # Batch rerank (or skip and take top_k)
    if no_rerank:
        return [c[:top_k_final] for c in candidates_per_query]
    return rerank_batch(query_texts, candidates_per_query, top_k=top_k_final, rerank_batch_size=rerank_batch_size)


def _faiss_cpu_to_gpu(cpu_index, gpu_id: int = 0):
    """Move a FAISS CPU index to GPU. On failure: exit unless ALLOW_CPU_FAISS=1, then return CPU index."""
    global _faiss_gpu_res
    import faiss
    try:
        if _faiss_gpu_res is None:
            _faiss_gpu_res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(_faiss_gpu_res, gpu_id, cpu_index)
        logger.info("FAISS index moved to GPU (gpu_id=%d)", gpu_id)
        return gpu_index
    except Exception as e:
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        logger.warning("FAISS GPU transfer failed (%s), using CPU index (ALLOW_CPU_FAISS=1).", e)
        return cpu_index


def init_retrieval(cfg: dict, device: str | None = None, embed_model=None):
    """Load indexes and embed model; set module globals so retrieve() works. Call once before using retrieve().
    If embed_model is provided, use it instead of loading a new one (e.g. when caller already loaded on CPU)."""
    global prec_bm25, prec_chunks, prec_faiss, prec_meta, stat_bm25, stat_chunks, stat_faiss, stat_meta, _embed_model, _cfg, reranker
    import faiss
    import pickle
    from sentence_transformers import SentenceTransformer

    if device is not None:
        dev = device
    elif embed_model is not None and str(getattr(embed_model, "device", "")).startswith("cpu"):
        dev = "cpu"
    else:
        dev = "cuda"
    gpu_id = 0
    if dev.startswith("cuda:") and len(dev) > 5:
        try:
            gpu_id = int(dev.split(":")[1])
        except ValueError:
            pass
    elif dev == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                gpu_id = torch.cuda.current_device()
        except Exception:
            pass

    with open(_resolve(cfg["indexes"]["bm25_precedents"]), 'rb') as f:
        d = pickle.load(f)
    prec_bm25 = d["bm25"]
    _ensure_bm25_numpy(prec_bm25)
    prec_chunks = d["chunks"]
    prec_faiss_cpu = faiss.read_index(_resolve(cfg["indexes"]["faiss_precedents"]))
    prec_faiss = prec_faiss_cpu if dev == "cpu" else _faiss_cpu_to_gpu(prec_faiss_cpu, gpu_id)
    del prec_faiss_cpu
    with open(_resolve(cfg["indexes"]["faiss_precedents_meta"])) as f:
        prec_meta = [json.loads(l) for l in f]

    with open(_resolve(cfg["indexes"]["bm25_statutes"]), 'rb') as f:
        d = pickle.load(f)
    stat_bm25 = d["bm25"]
    _ensure_bm25_numpy(stat_bm25)
    stat_chunks = d["chunks"]
    stat_faiss_cpu = faiss.read_index(_resolve(cfg["indexes"]["faiss_statutes"]))
    stat_faiss = stat_faiss_cpu if dev == "cpu" else _faiss_cpu_to_gpu(stat_faiss_cpu, gpu_id)
    del stat_faiss_cpu
    with open(_resolve(cfg["indexes"]["faiss_statutes_meta"])) as f:
        stat_meta = [json.loads(l) for l in f]

    if embed_model is not None:
        _embed_model = embed_model
        if not hasattr(_embed_model, "max_seq_length") or _embed_model.max_seq_length != 1024:
            _embed_model.max_seq_length = 1024
        dev = str(getattr(embed_model, "device", "cpu"))
    else:
        _embed_model = SentenceTransformer(cfg["models"]["embedder"], device=dev)
        _embed_model.max_seq_length = 1024
    _cfg = cfg
    reranker = get_reranker(cfg, device=dev)
    return _embed_model


def compute_recall_at_k(dev_path: str, embed_model, cfg: dict, k_values: List[int] = None) -> dict:
    if k_values is None:
        k_values = [20, 50, 100]
    recalls = {k: [] for k in k_values}
    dev_path = _resolve(dev_path)

    with open(dev_path) as f:
        for line in f:
            case = json.loads(line)
            gt_article_ids = set(labels_to_article_ids(case.get("labels", [])))
            if not gt_article_ids:
                continue

            retrieved = retrieve(case["fact"], embed_model, cfg)

            for k in k_values:
                top_k_ids = set()
                for chunk in retrieved[:k]:
                    if chunk.get("source") == "statute":
                        top_k_ids.add(chunk.get("article_id", ""))
                    else:
                        top_k_ids.update(chunk.get("article_ids", []))
                recall = len(gt_article_ids & top_k_ids) / len(gt_article_ids)
                recalls[k].append(recall)

    return {k: (sum(v) / len(v)) if v else 0.0 for k, v in recalls.items()}


def compute_recall_at_k_batched(
    dev_path: str,
    embed_model,
    cfg: dict,
    k_values: List[int] | None = None,
    batch_size: int = 64,
    rerank_batch_size: int = 64,
    max_cases: int | None = None,
    no_rerank: bool = False,
) -> dict:
    """Batched evaluation: encode and rerank in batches for much faster throughput."""
    if k_values is None:
        k_values = [20, 50, 100]
    recalls = {k: [] for k in k_values}
    dev_path = _resolve(dev_path)

    cases = []
    with open(dev_path) as f:
        for line in f:
            case = json.loads(line)
            gt = set(labels_to_article_ids(case.get("labels", [])))
            if not gt:
                continue
            cases.append({"fact": case["fact"], "gt_article_ids": gt})

    if max_cases is not None:
        cases = cases[:max_cases]
    n = len(cases)
    logger.info("Computing recall over %d cases in batches of %d", n, batch_size)

    for start in range(0, n, batch_size):
        batch = cases[start : start + batch_size]
        facts = [c["fact"] for c in batch]
        retrieved_list = retrieve_batch(
            facts, embed_model, cfg, rerank_batch_size=rerank_batch_size, no_rerank=no_rerank
        )
        for c, retrieved in zip(batch, retrieved_list):
            gt_article_ids = c["gt_article_ids"]
            for k in k_values:
                top_k_ids = set()
                for chunk in retrieved[:k]:
                    if chunk.get("source") == "statute":
                        top_k_ids.add(chunk.get("article_id", ""))
                    else:
                        top_k_ids.update(chunk.get("article_ids", []))
                recall = len(gt_article_ids & top_k_ids) / len(gt_article_ids)
                recalls[k].append(recall)
        if (start + batch_size) % (batch_size * 10) == 0 or start + batch_size >= n:
            logger.info("  Processed %d / %d", min(start + batch_size, n), n)

    return {k: (sum(v) / len(v)) if v else 0.0 for k, v in recalls.items()}


def _run_worker(chunk_idx: int, num_gpus: int, dev_path: str, config_path: str, batch_size: int) -> dict:
    """Run recall evaluation on one chunk of data on one GPU. Used with multiprocessing."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(chunk_idx % num_gpus)
    # Re-import so this process gets its own CUDA context
    import torch
    torch.cuda.set_device(0)  # within this process we only see one GPU
    cfg = load_config(config_path)
    dev_path = _resolve(dev_path)
    cases = []
    with open(dev_path) as f:
        for line in f:
            case = json.loads(line)
            gt = set(labels_to_article_ids(case.get("labels", [])))
            if not gt:
                continue
            cases.append({"fact": case["fact"], "gt_article_ids": gt})
    # This worker processes indices chunk_idx, chunk_idx + num_gpus, chunk_idx + 2*num_gpus, ...
    my_indices = list(range(chunk_idx, len(cases), num_gpus))
    if not my_indices:
        return {20: [], 50: [], 100: []}
    my_cases = [cases[i] for i in my_indices]
    embed_model = init_retrieval(cfg, device="cuda")
    k_values = [20, 50, 100]
    recalls = {k: [] for k in k_values}
    for start in range(0, len(my_cases), batch_size):
        batch = my_cases[start : start + batch_size]
        facts = [c["fact"] for c in batch]
        retrieved_list = retrieve_batch(facts, embed_model, cfg, rerank_batch_size=64)
        for c, retrieved in zip(batch, retrieved_list):
            gt_article_ids = c["gt_article_ids"]
            for k in k_values:
                top_k_ids = set()
                for chunk in retrieved[:k]:
                    if chunk.get("source") == "statute":
                        top_k_ids.add(chunk.get("article_id", ""))
                    else:
                        top_k_ids.update(chunk.get("article_ids", []))
                recall = len(gt_article_ids & top_k_ids) / len(gt_article_ids)
                recalls[k].append(recall)
    return recalls


def _run_accelerate_eval(
    dev_path: str,
    cfg: dict,
    batch_size: int,
    k_values: List[int],
    accelerator,
) -> dict:
    """Run batched recall eval on this rank's chunk; return per-case recalls for gather."""
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = str(accelerator.device)

    dev_path = _resolve(dev_path)
    cases = []
    with open(dev_path) as f:
        for line in f:
            case = json.loads(line)
            gt = set(labels_to_article_ids(case.get("labels", [])))
            if not gt:
                continue
            cases.append({"fact": case["fact"], "gt_article_ids": gt})

    my_indices = list(range(rank, len(cases), world_size))
    my_cases = [cases[i] for i in my_indices]
    if not my_cases:
        return {k: [] for k in k_values}

    if rank == 0:
        logger.info("Accelerate: %d processes, batch_size=%d, ~%d cases/rank", world_size, batch_size, len(my_cases))

    embed_model = init_retrieval(cfg, device=device)
    recalls = {k: [] for k in k_values}
    for start in range(0, len(my_cases), batch_size):
        batch = my_cases[start : start + batch_size]
        facts = [c["fact"] for c in batch]
        retrieved_list = retrieve_batch(facts, embed_model, cfg, rerank_batch_size=batch_size)
        for c, retrieved in zip(batch, retrieved_list):
            gt_article_ids = c["gt_article_ids"]
            for k in k_values:
                top_k_ids = set()
                for chunk in retrieved[:k]:
                    if chunk.get("source") == "statute":
                        top_k_ids.add(chunk.get("article_id", ""))
                    else:
                        top_k_ids.update(chunk.get("article_ids", []))
                recall = len(gt_article_ids & top_k_ids) / len(gt_article_ids)
                recalls[k].append(recall)
        if rank == 0 and (start + batch_size) % (batch_size * 5) == 0:
            logger.info("  Rank 0 processed %d / %d", min(start + batch_size, len(my_cases)), len(my_cases))

    return recalls


def main() -> int:
    import argparse
    import multiprocessing
    import torch

    parser = argparse.ArgumentParser(description="Hybrid retrieval evaluation (dual-index, RRF, rerank, recall gate)")
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Use dev for gate; test only after gate passes")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for encoding and rerank (larger = faster, more VRAM)")
    parser.add_argument("--num_gpus", type=int, default=0, help="If > 1 (and not using Accelerate), run N parallel workers for ~Nx speedup")
    parser.add_argument("--max_cases", type=int, default=None, help="Limit evaluation to first N dev cases (e.g. 500 for quick gate check)")
    parser.add_argument("--no_rerank", action="store_true", help="Skip cross-encoder rerank; use RRF-only top_k for faster eval")
    args = parser.parse_args()

    set_seeds(RANDOM_SEED)
    assert torch.cuda.is_available(), "[FATAL] CUDA required for retrieval evaluation."

    cfg = load_config(args.config)
    dev_path = cfg["data"]["cail_dev"]
    k_values = [20, 50, 100]

    # Prefer Accelerate when launched via: accelerate launch --multi_gpu eval_retrieval_hybrid.py --split dev
    accelerator = None
    try:
        from accelerate import Accelerator
        accelerator = Accelerator()
    except Exception:
        pass

    # Kernel 5.4 can cause NCCL/distributed to hang; avoid Accelerate multi-GPU on such systems
    def _kernel_version_ok():
        try:
            import platform
            rel = platform.release()
            parts = rel.split(".")[:2]
            major = int(parts[0]) if parts else 0
            minor = int(parts[1]) if len(parts) > 1 else 0
            return (major, minor) >= (5, 5)
        except Exception:
            return True

    if accelerator is not None and accelerator.num_processes > 1 and not _kernel_version_ok():
        logger.error(
            "Kernel version is below 5.5.0; Accelerate multi-GPU can hang on this system. "
            "Use the script's built-in multi-GPU instead (no accelerate launch):"
        )
        logger.error("  python scripts/eval_retrieval_hybrid.py --split dev --batch_size 64 --num_gpus 4")
        sys.exit(1)

    if accelerator is not None and accelerator.num_processes > 1:
        # Accelerate multi-GPU: each rank runs on its device, then we gather recalls to rank 0
        my_recalls = _run_accelerate_eval(dev_path, cfg, args.batch_size, k_values, accelerator)
        import torch.distributed as dist
        gather_obj = [my_recalls[20], my_recalls[50], my_recalls[100]]
        all_objs = [None] * accelerator.num_processes
        dist.all_gather_object(all_objs, gather_obj)
        if accelerator.is_main_process:
            recall_scores = {}
            for k, ki in zip(k_values, (0, 1, 2)):
                merged = []
                for obj in all_objs:
                    merged.extend(obj[ki])
                recall_scores[k] = (sum(merged) / len(merged)) if merged else 0.0
            logger.info("Merged recall from %d Accelerate processes", accelerator.num_processes)
        else:
            recall_scores = {k: 0.0 for k in k_values}
        # Broadcast pass/fail so all ranks exit with same code
        threshold = cfg["retrieval"]["recall_gate_threshold"]
        if accelerator.is_main_process:
            gate_ok = 1 if recall_scores.get(50, 0.0) >= threshold else 0
        else:
            gate_ok = 0
        gate_tensor = torch.tensor([gate_ok], device=accelerator.device, dtype=torch.int32)
        dist.broadcast(gate_tensor, src=0)
        gate_passed = int(gate_tensor.item()) == 1
    elif args.num_gpus > 1:
        num_gpus = min(args.num_gpus, torch.cuda.device_count())
        logger.info("Using %d GPUs in parallel (batch_size=%d per worker)", num_gpus, args.batch_size)
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(num_gpus) as pool:
            worker_args = [
                (chunk_idx, num_gpus, dev_path, args.config, args.batch_size)
                for chunk_idx in range(num_gpus)
            ]
            results = pool.starmap(_run_worker, worker_args)
        recall_scores = {}
        for k in k_values:
            merged = []
            for r in results:
                merged.extend(r.get(k, []))
            recall_scores[k] = (sum(merged) / len(merged)) if merged else 0.0
        logger.info("Merged recall from %d workers", num_gpus)
        gate_passed = None  # computed below from recall_scores
    else:
        gate_passed = None
        _embed_model = init_retrieval(cfg)
        logger.info("Precedent index: %d chunks", len(prec_chunks))
        logger.info("Statute index: %d chunks", len(stat_chunks))
        logger.info("[RETRIEVAL GATE] Evaluating Recall@K on dev set (batched, batch_size=%d)...", args.batch_size)
        recall_scores = compute_recall_at_k_batched(
            dev_path, _embed_model, cfg,
            k_values=k_values,
            batch_size=args.batch_size,
            rerank_batch_size=args.batch_size,
            max_cases=args.max_cases,
            no_rerank=args.no_rerank,
        )

    threshold = cfg["retrieval"]["recall_gate_threshold"]
    if gate_passed is None:
        gate_passed = recall_scores.get(50, 0.0) >= threshold

    # Only main process (or single-GPU) writes and prints
    is_main = accelerator is None or not hasattr(accelerator, "is_main_process") or accelerator.is_main_process
    if is_main:
        results = {f"recall_at_{k}": round(v, 4) for k, v in recall_scores.items()}
        out_path = _resolve(cfg["output"]["retrieval_eval"])
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        for k, v in recall_scores.items():
            logger.info("  Recall@%s: %.4f", k, v)
        if not gate_passed:
            logger.error("[GATE FAILED] Recall@50=%.4f < %s", recall_scores.get(50, 0.0), threshold)
            logger.error("Fix retrieval before running agent pipeline. Check chunking and index quality.")
        else:
            logger.info("[GATE PASSED] Recall@50=%.4f >= %s", recall_scores.get(50, 0.0), threshold)
            logger.info("Retrieval quality sufficient. Proceed to agent pipeline.")
    sys.exit(0 if gate_passed else 1)


if __name__ == "__main__":
    raise SystemExit(main())
