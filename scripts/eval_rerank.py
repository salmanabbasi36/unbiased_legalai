"""
Cross-encoder reranking on top of hybrid retrieval (leakage-safe).

- Input: top 200 chunk candidates from existing Hybrid (Dense + BM25 RRF).
- Rerank with cross-encoder [CLS] query [SEP] chunk [SEP], then dedupe by article_id, top N=20.
- Same 100 test queries for fair comparison with Dense-only and Hybrid (no rerank).
- No ground-truth used during reranking.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Same as hybrid
EMB_DIR = REPO_ROOT / "data" / "processed" / "embeddings"
CHUNK_INDEX_PATH = EMB_DIR / "law_chunk_index.faiss"
CHUNK_ID_MAPPING_PATH = EMB_DIR / "law_chunk_id_mapping.json"
CHUNK_INDEX_CONFIG_PATH = EMB_DIR / "law_chunk_index_config.json"
BM25_PKL = REPO_ROOT / "data" / "processed" / "bm25" / "bm25_chunks.pkl"
LAW_CHUNKS_JSONL = REPO_ROOT / "data" / "processed" / "law_chunks.jsonl"
CAIL_ROOT = REPO_ROOT / "data" / "processed" / "cail_splits"

# Outputs
RERANK_EXP_DIR = REPO_ROOT / "experiments" / "rerank_results"
RERANK_TEST_METRICS = RERANK_EXP_DIR / "test_metrics.json"
RERANK_PER_CASE = RERANK_EXP_DIR / "per_case_results.jsonl"
RERANK_COMPARISON = RERANK_EXP_DIR / "comparison_notes.txt"

# Best local cross-encoder: BGE reranker (Chinese + English, same family as bge-m3)
DEFAULT_RERANKER_PATH = "/home/share/models/modelscope/bge/bge-reranker-base"

RANDOM_SEED = 42

_faiss_gpu_res = None


def _faiss_cpu_to_gpu(cpu_index, gpu_id: int = 0):
    """Move a FAISS CPU index to GPU. On failure: exit unless ALLOW_CPU_FAISS=1, then return CPU index."""
    global _faiss_gpu_res
    import faiss
    try:
        if _faiss_gpu_res is None:
            _faiss_gpu_res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(_faiss_gpu_res, gpu_id, cpu_index)
        logger.info("FAISS dense index moved to GPU (gpu_id=%d)", gpu_id)
        return gpu_index
    except Exception as e:
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        logger.warning("FAISS GPU transfer failed (%s), using CPU index (ALLOW_CPU_FAISS=1).", e)
        return cpu_index

# Query expansion for retrieval (not used for reranker)
QUERY_EXPANSION_SUFFIX = " 法律法规 法律条款 司法解释 条文 规定"


def expand_query_for_retrieval(fact: str, enabled: bool = True) -> str:
    """Append legal-domain terms for retrieval stage only."""
    if not enabled or not fact:
        return fact
    return (fact.strip() + QUERY_EXPANSION_SUFFIX).strip()
TOP_CHUNKS_FOR_RERANK = 500  # Increased from 200 to give reranker more candidates
TOP_ARTICLES_AFTER_RERANK = 20
MAX_TEST_QUERIES = 100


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


def load_chunk_texts() -> List[Dict]:
    """Load law_chunks.jsonl; index i = vector_id (FAISS doc_id)."""
    chunks = []
    with open(LAW_CHUNKS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def tokenize_zh(text: str) -> List[str]:
    import jieba
    tokens = jieba.lcut(text, HMM=False)
    return [t.strip() for t in tokens if t and t.strip()]


def rrf_fuse(dense_rank: Dict[int, int], sparse_rank: Dict[int, int], rrf_k: int) -> Dict[int, float]:
    scores = {}
    for doc_id, r in dense_rank.items():
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + r)
    for doc_id, r in sparse_rank.items():
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + r)
    return scores


def hybrid_retrieve_top_chunks(
    dense_index,
    dense_id_mapping: Dict[str, Dict],
    bm25,
    embed_model,
    chunk_texts: List[Dict],
    query_text: str,
    dense_k: int,
    sparse_k: int,
    rrf_k: int,
    top_k_chunks: int,
    query_expansion: bool = True,
) -> List[Tuple[int, str, str]]:
    """Return top_k_chunks as [(doc_id, article_id, chunk_text), ...] (no article dedup)."""
    import faiss
    q = expand_query_for_retrieval(query_text, enabled=query_expansion)
    # Encode query
    embed_model.max_seq_length = 512
    q_emb = embed_model.encode([q], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    n = np.linalg.norm(q_emb, axis=1, keepdims=True)
    n[n == 0] = 1.0
    q_emb = q_emb / n

    _, dense_neighbors = dense_index.search(q_emb.astype(np.float32), dense_k)
    dense_list = dense_neighbors[0].tolist()
    dense_rank = {int(doc_id): rank for rank, doc_id in enumerate(dense_list, start=1)}

    q_tokens = tokenize_zh(q)
    scores = np.asarray(bm25.get_scores(q_tokens))
    if sparse_k >= len(scores):
        sparse_top = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, sparse_k)[:sparse_k]
        sparse_top = idx[np.argsort(-scores[idx])]
    sparse_rank = {int(doc_id): rank for rank, doc_id in enumerate(sparse_top.tolist(), start=1)}

    fused = rrf_fuse(dense_rank, sparse_rank, rrf_k=rrf_k)
    fused_sorted = sorted(fused.items(), key=lambda x: x[1], reverse=True)

    out = []
    for doc_id, _ in fused_sorted[:top_k_chunks]:
        meta = dense_id_mapping.get(str(doc_id))
        if not meta:
            continue
        article_id = meta.get("article_id", "")
        if 0 <= doc_id < len(chunk_texts):
            chunk_text = chunk_texts[doc_id].get("chunk_text", "") or ""
        else:
            chunk_text = ""
        out.append((doc_id, article_id, chunk_text))
    return out


def rerank_and_dedup(
    query: str,
    candidates: List[Tuple[int, str, str]],
    score_fn,
    top_n_articles: int = 20,
) -> List[str]:
    """Score (query, chunk_text) with score_fn(pairs) -> list of float; sort; dedupe by article_id; return top N articles."""
    if not candidates:
        return []
    pairs = [(query, ct) for (_, _, ct) in candidates]
    scores = score_fn(pairs)
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    # Sort by score descending
    indexed = list(zip(scores, candidates))
    indexed.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    articles = []
    for _, (_, article_id, _) in indexed:
        if article_id and article_id not in seen:
            seen.add(article_id)
            articles.append(article_id)
            if len(articles) >= top_n_articles:
                break
    return articles


def labels_to_article_ids(labels: Sequence[str]) -> List[str]:
    out = set()
    for lab in labels:
        if not lab:
            continue
        if "||" in lab:
            _, art_ref = lab.split("||", 1)
        else:
            art_ref = lab
        art_ref = art_ref.strip()
        if not art_ref:
            continue
        out.update({art_ref, f"第{art_ref}", f"{art_ref}条", f"第{art_ref}条"})
    return sorted(out)


def iter_cail_test(max_cases: int):
    for domain in ("civil", "criminal"):
        path = CAIL_ROOT / domain / "test.jsonl"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if max_cases <= 0:
                    return
                line = line.strip()
                if line:
                    max_cases -= 1
                    yield json.loads(line)


def resolve_device(requested: str) -> str:
    """Use cuda if available and requested; else fall back to cpu."""
    if requested == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        logger.warning("CUDA requested but unavailable; using CPU")
    return "cpu"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Cross-encoder reranking on hybrid retrieval")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--cross_encoder", type=str, default=DEFAULT_RERANKER_PATH,
                        help="Reranker model: local path (BGE or HF-style) or HuggingFace id. Default: BGE reranker on /home/share")
    parser.add_argument("--dense_k", type=int, default=500, help="Retrieve enough chunks for top_chunks")
    parser.add_argument("--sparse_k", type=int, default=500, help="Retrieve enough chunks for top_chunks")
    parser.add_argument("--rrf_k", type=int, default=60)
    parser.add_argument("--top_chunks", type=int, default=500, help="Top chunks to rerank (more = better recall)")
    parser.add_argument("--top_articles", type=int, default=20)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--no_query_expansion", action="store_true", help="Disable legal-term query expansion for retrieval")
    args = parser.parse_args()

    set_seeds()
    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    RERANK_EXP_DIR.mkdir(parents=True, exist_ok=True)
    if RERANK_PER_CASE.exists():
        RERANK_PER_CASE.unlink()

    # Load chunk texts (vector_id = line index)
    logger.info("Loading chunk texts from %s", LAW_CHUNKS_JSONL)
    chunk_texts = load_chunk_texts()
    logger.info("Loaded %d chunks", len(chunk_texts))

    # Load hybrid components
    import faiss
    import pickle
    from sentence_transformers import SentenceTransformer, CrossEncoder

    dense_index = faiss.read_index(str(CHUNK_INDEX_PATH))
    if device == "cuda":
        try:
            import torch
            gpu_id = int(torch.cuda.current_device())
        except Exception:
            gpu_id = 0
        dense_index = _faiss_cpu_to_gpu(dense_index, gpu_id)
    with open(CHUNK_ID_MAPPING_PATH, "r", encoding="utf-8") as f:
        dense_id_mapping = json.load(f)
    with open(CHUNK_INDEX_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    embed_model_path = cfg["model_path"]
    logger.info("Loading embedding model from %s", embed_model_path)
    embed_model = SentenceTransformer(embed_model_path, device=device)
    embed_model.eval()

    import rank_bm25  # required for unpickling bm25_chunks.pkl
    with open(BM25_PKL, "rb") as f:
        bm25 = pickle.load(f)["bm25"]

    # Use BGE reranker (FlagEmbedding) if path points to bge-reranker; else sentence_transformers CrossEncoder
    reranker_path = args.cross_encoder
    use_bge = "bge-reranker" in reranker_path or (os.path.isdir(reranker_path) and (Path(reranker_path) / "configuration.json").exists())
    score_fn = None
    if use_bge and os.path.isdir(reranker_path):
        try:
            from FlagEmbedding import FlagReranker
            logger.info("Loading BGE reranker (FlagEmbedding): %s", reranker_path)
            _bge = FlagReranker(reranker_path, use_fp16=(device == "cuda"), devices=[device])
            def score_fn(pairs):
                # FlagReranker expects list of [query, passage]
                list_pairs = [[q, p] for q, p in pairs]
                return _bge.compute_score(list_pairs)
        except Exception as e:
            logger.warning("FlagReranker load failed (%s), falling back to CrossEncoder", e)
            use_bge = False
    if not use_bge or score_fn is None:
        logger.info("Loading cross-encoder (sentence_transformers): %s", reranker_path)
        try:
            cross_encoder = CrossEncoder(reranker_path, device=device)
        except OSError as e:
            if "offline" in str(e).lower() or "couldn't connect" in str(e).lower() or "LocalEntryNotFoundError" in str(type(e).__name__):
                logger.error(
                    "Cross-encoder could not be loaded (offline/cache). "
                    "Use local BGE reranker: --cross_encoder /home/share/models/modelscope/bge/bge-reranker-base "
                    "or download cross-encoder/ms-marco-MiniLM-L-6-v2 and pass its local path."
                )
            raise
        _ce = cross_encoder
        def score_fn(pairs):
            s = _ce.predict(pairs, batch_size=32, show_progress_bar=False)
            return s.tolist() if hasattr(s, "tolist") else list(s)

    query_expansion = not args.no_query_expansion
    num_queries = 0
    sum_p, sum_r, sum_f1 = 0.0, 0.0, 0.0
    latencies_ms = []
    per_case = []

    for case in iter_cail_test(args.max_queries):
        case_id = case.get("case_id")
        query = case.get("fact") or ""
        labels = case.get("labels") or []
        gt = labels_to_article_ids(labels)
        if not gt:
            continue

        t0 = time.perf_counter()
        # 1) Top chunks from hybrid (with query expansion for retrieval)
        candidates = hybrid_retrieve_top_chunks(
            dense_index,
            dense_id_mapping,
            bm25,
            embed_model,
            chunk_texts,
            query,
            dense_k=args.dense_k,
            sparse_k=args.sparse_k,
            rrf_k=args.rrf_k,
            top_k_chunks=args.top_chunks,
            query_expansion=query_expansion,
        )
        # 2) Rerank and dedup to top N articles
        retrieved = rerank_and_dedup(
            query,
            candidates,
            score_fn,
            top_n_articles=args.top_articles,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Metrics @ N=20
        n = args.top_articles
        hit = len(set(retrieved[:n]) & set(gt))
        p = hit / float(n)
        r = hit / float(len(gt))
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        sum_p += p
        sum_r += r
        sum_f1 += f1
        num_queries += 1

        per_case.append({
            "case_id": case_id,
            "num_labels": len(gt),
            "retrieved_articles": retrieved,
            "P@20": p,
            "R@20": r,
            "F1@20": f1,
        })

        with open(RERANK_PER_CASE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"case_id": case_id, "num_labels": len(gt), "retrieved_articles": retrieved,
                               "P@20": p, "R@20": r, "F1@20": f1}, ensure_ascii=False) + "\n")

    if num_queries == 0:
        logger.error("No test queries with labels found")
        return 1

    macro_p = sum_p / num_queries
    macro_r = sum_r / num_queries
    macro_f1 = sum_f1 / num_queries
    mean_latency = float(np.mean(latencies_ms))

    avg_labels = sum(p["num_labels"] for p in per_case) / num_queries
    test_metrics = {
        "num_queries": num_queries,
        "avg_labels_per_case": avg_labels,
        "top_chunks_reranked": args.top_chunks,
        "top_articles_after_rerank": args.top_articles,
        "P@20": macro_p,
        "R@20": macro_r,
        "F1@20": macro_f1,
        "latency_ms": {"mean": mean_latency, "median": float(np.median(latencies_ms)), "p95": float(np.percentile(latencies_ms, 95))},
        "cross_encoder_model": args.cross_encoder,
    }

    RERANK_TEST_METRICS.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    logger.info("Saved test metrics to %s", RERANK_TEST_METRICS)

    # Load baselines (same 100 queries)
    dense_path = REPO_ROOT / "experiments" / "retrieval_results" / "chunk_level_evaluation_100.json"
    hybrid_path = REPO_ROOT / "experiments" / "hybrid_results" / "test_metrics.json"
    dense_f1 = dense_p = dense_r = None
    hybrid_f1 = hybrid_p = hybrid_r = None
    if dense_path.exists():
        d = json.loads(dense_path.read_text())
        pn = d.get("per_n") or {}
        n20 = pn.get("20") or pn.get(20) or {}
        dense_p = n20.get("precision")
        dense_r = n20.get("recall")
        dense_f1 = n20.get("f1")
    if hybrid_path.exists():
        h = json.loads(hybrid_path.read_text())
        locked = h.get("locked_metrics") or (h.get("metrics_all_n") or {}).get("per_n", {}).get("20", {})
        if isinstance(locked, dict):
            hybrid_p = locked.get("precision")
            hybrid_r = locked.get("recall")
            hybrid_f1 = locked.get("f1")

    lines = [
        "Cross-Encoder Reranking vs Baselines (same 100 test queries)",
        "=" * 60,
        f"Rerank (top {args.top_chunks} chunks -> CE -> dedup -> top {args.top_articles} articles):",
        f"  P@20 = {macro_p:.4f},  R@20 = {macro_r:.4f},  F1@20 = {macro_f1:.4f}",
        f"  Mean latency per query: {mean_latency:.1f} ms",
        "",
    ]
    if dense_f1 is not None:
        lines.append(f"Dense-only (chunk_k=100, N=20):  P@20 = {dense_p:.4f},  R@20 = {dense_r:.4f},  F1@20 = {dense_f1:.4f}")
        lines.append(f"  Delta F1 (rerank - dense) = {macro_f1 - dense_f1:+.4f}")
        lines.append("")
    if hybrid_f1 is not None:
        lines.append(f"Hybrid (no rerank):          P@20 = {hybrid_p:.4f},  R@20 = {hybrid_r:.4f},  F1@20 = {hybrid_f1:.4f}")
        lines.append(f"  Delta F1 (rerank - hybrid) = {macro_f1 - hybrid_f1:+.4f}")
        lines.append("")
    success = (dense_f1 is not None and (macro_f1 - dense_f1) >= 0.01) or (hybrid_f1 is not None and (macro_f1 - hybrid_f1) >= 0.01)
    lines.append(f"Success (Delta F1 >= +0.01): {'Yes' if success else 'No'}")
    if not success and (dense_f1 is not None or hybrid_f1 is not None):
        lines.append("If F1 did not improve meaningfully, the issue may be recall at 200 chunks rather than ranking.")
    RERANK_COMPARISON.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved comparison notes to %s", RERANK_COMPARISON)

    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
