"""
Phase 4: Chunk-level retrieval evaluation with article deduplication.

Retrieves top K chunks, maps to article_ids, deduplicates, keeps top N articles.
Reuses Phase 3 evaluation protocol but with chunk-level retrieval.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO_ROOT / "scripts"))
EMB_DIR = REPO_ROOT / "data" / "processed" / "embeddings"
CHUNK_INDEX_PATH = EMB_DIR / "law_chunk_index.faiss"
CHUNK_ID_MAPPING_PATH = EMB_DIR / "law_chunk_id_mapping.json"
CHUNK_INDEX_CONFIG_PATH = EMB_DIR / "law_chunk_index_config.json"
INDEX_CONFIG_PATH = EMB_DIR / "index_config.json"

CAIL_ROOT = REPO_ROOT / "data" / "processed" / "cail_splits"
EXP_DIR = REPO_ROOT / "experiments" / "retrieval_results"
CHUNK_EVAL_PATH = EXP_DIR / "chunk_level_evaluation.json"
PHASE3_METRICS_PATH = EXP_DIR / "test_metrics.json"

RANDOM_SEED = 42

# Retrieval parameters
CHUNK_K_VALUES = [100, 500]  # Retrieve top K chunks (500 for better recall)
ARTICLE_N_VALUES = [5, 10, 15, 20]  # Keep top N unique articles
ARTICLE_RRF_K = 60  # RRF constant for article-level scoring (1/(k+rank) per chunk)

# Query expansion: legal-domain terms to bias retrieval toward law text
QUERY_EXPANSION_SUFFIX = " 法律法规 法律条款 司法解释 条文 规定"

_faiss_gpu_res = None  # hold StandardGpuResources so GPU index stays valid


def _faiss_cpu_to_gpu(cpu_index, gpu_id: int = 0):
    """Move a FAISS CPU index to GPU. On failure: exit unless ALLOW_CPU_FAISS=1, then return CPU index."""
    global _faiss_gpu_res
    import faiss
    try:
        if _faiss_gpu_res is None:
            _faiss_gpu_res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(_faiss_gpu_res, gpu_id, cpu_index)
        logger.info("FAISS chunk index moved to GPU (gpu_id=%d)", gpu_id)
        return gpu_index
    except Exception as e:
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        logger.warning("FAISS GPU transfer failed (%s), using CPU index (ALLOW_CPU_FAISS=1).", e)
        return cpu_index


def expand_query_for_retrieval(fact: str, enabled: bool = True) -> str:
    """Append legal-domain terms to query to bridge vocabulary gap with law texts."""
    if not enabled or not fact:
        return fact
    return (fact.strip() + QUERY_EXPANSION_SUFFIX).strip()


def set_seeds(seed: int = RANDOM_SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_chunk_index_and_mapping():
    import faiss
    
    logger.info("Loading chunk index from %s", CHUNK_INDEX_PATH)
    index = faiss.read_index(str(CHUNK_INDEX_PATH))
    
    logger.info("Loading chunk ID mapping from %s", CHUNK_ID_MAPPING_PATH)
    with open(CHUNK_ID_MAPPING_PATH, "r", encoding="utf-8") as f:
        id_mapping = json.load(f)
    
    with open(CHUNK_INDEX_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    
    dim = cfg["embedding_dim"]
    model_path = cfg["model_path"]
    
    return index, id_mapping, cfg, dim, model_path


def load_embedding_model(model_path: str, device: str):
    from sentence_transformers import SentenceTransformer
    
    logger.info("Loading SentenceTransformer from %s (device=%s)", model_path, device)
    model = SentenceTransformer(model_path, device=device)
    model.eval()
    return model


def encode_queries(model, texts: Sequence[str], batch_size: int = 64, max_seq_length: int = 512) -> np.ndarray:
    """Encode queries with normalization."""
    model.max_seq_length = max_seq_length
    emb = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb


def iter_cail_cases(split: str):
    """Yield CAIL cases."""
    assert split in {"train", "dev", "test"}
    for domain in ("civil", "criminal"):
        path = CAIL_ROOT / domain / f"{split}.jsonl"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def labels_to_article_ids(labels: Sequence[str]) -> List[str]:
    """Map CAIL labels to article_id strings."""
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
        candidates = {
            art_ref,
            f"第{art_ref}",
            f"{art_ref}条",
            f"第{art_ref}条",
        }
        out.update(candidates)
    return sorted(out)


def retrieve_chunks_to_articles(
    index,
    id_mapping: Dict[str, Dict],
    query_emb: np.ndarray,
    chunk_k: int,
    article_n: int,
    rrf_k: int = ARTICLE_RRF_K,
) -> List[str]:
    """Retrieve top chunk_k chunks, map to article_ids, RRF-score per article, return top article_n.

    Uses RRF over chunks: score(article) = sum over all chunks of 1/(rrf_k + rank).
    Articles with multiple highly-ranked chunks score higher than those with only one.
    """
    import faiss

    # Retrieve top chunk_k chunks
    distances, neighbors = index.search(query_emb.astype(np.float32), chunk_k)

    # Map chunks to articles with RRF accumulation (favors articles with multiple good chunks)
    article_scores = defaultdict(float)
    for rank, vid in enumerate(neighbors[0].tolist(), start=1):
        vec_id = str(vid)
        meta = id_mapping.get(vec_id)
        if not meta:
            continue
        article_id = meta.get("article_id", "")
        if article_id:
            article_scores[article_id] += 1.0 / (rrf_k + rank)

    # Sort articles by score (descending) and take top N
    sorted_articles = sorted(article_scores.items(), key=lambda x: x[1], reverse=True)
    return [aid for aid, _ in sorted_articles[:article_n]]


def compute_metrics_for_case(
    retrieved_article_ids: List[str],
    gt_article_ids: List[str],
    n_values: Sequence[int],
) -> Dict[str, Dict[int, float]]:
    """Compute P@N, R@N, F1@N for article-level evaluation."""
    gt_set = set(gt_article_ids)
    if not gt_set:
        return {
            "precision": {n: 0.0 for n in n_values},
            "recall": {n: 0.0 for n in n_values},
            "f1": {n: 0.0 for n in n_values},
        }
    
    prec = {}
    rec = {}
    f1 = {}
    for n in n_values:
        topn = retrieved_article_ids[:n]
        hit = len(set(topn) & gt_set)
        p = hit / float(n)
        r = hit / float(len(gt_set))
        if p + r > 0:
            f = 2.0 * p * r / (p + r)
        else:
            f = 0.0
        prec[n] = p
        rec[n] = r
        f1[n] = f
    
    return {"precision": prec, "recall": rec, "f1": f1}


def evaluate_split(
    split: str,
    index,
    id_mapping: Dict[str, Dict],
    model,
    chunk_k: int,
    article_n_values: Sequence[int],
    max_cases: int | None = None,
    query_expansion: bool = True,
) -> Tuple[Dict, List[float], Dict]:
    """Evaluate chunk-level retrieval."""
    article_n_values = sorted(set(int(n) for n in article_n_values))
    max_n = max(article_n_values)
    
    num_queries = 0
    num_queries_with_labels = 0
    avg_labels_den = 0
    
    prec_sum = {n: 0.0 for n in article_n_values}
    rec_sum = {n: 0.0 for n in article_n_values}
    f1_sum = {n: 0.0 for n in article_n_values}
    
    latencies_ms = []
    chunk_recall_at_k = {chunk_k: 0}  # Track recall for current chunk_k
    
    logger.info("Evaluating split=%s (chunk_k=%d)", split, chunk_k)
    
    for case in iter_cail_cases(split):
        if max_cases is not None and num_queries >= max_cases:
            break
        
        case_id = case.get("case_id")
        fact = case.get("fact") or ""
        labels = case.get("labels") or []
        gt_article_ids = labels_to_article_ids(labels)
        
        num_queries += 1
        avg_labels_den += len(gt_article_ids)
        if gt_article_ids:
            num_queries_with_labels += 1
        
        start = time.perf_counter()
        query = expand_query_for_retrieval(fact, enabled=query_expansion)
        q_emb = encode_queries(model, [query])
        retrieved_articles = retrieve_chunks_to_articles(index, id_mapping, q_emb, chunk_k, max_n)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)
        
        # Compute chunk-level recall (if any retrieved chunk belongs to a GT article)
        gt_set = set(gt_article_ids)
        retrieved_set = set(retrieved_articles)
        if gt_set:
            chunk_hit = len(retrieved_set & gt_set) > 0
            chunk_recall_at_k[chunk_k] += (1.0 if chunk_hit else 0.0)
        
        case_metrics = compute_metrics_for_case(retrieved_articles, gt_article_ids, article_n_values)
        
        if gt_article_ids:
            for n in article_n_values:
                prec_sum[n] += case_metrics["precision"][n]
                rec_sum[n] += case_metrics["recall"][n]
                f1_sum[n] += case_metrics["f1"][n]
    
    if num_queries_with_labels == 0:
        macro_metrics = {
            "num_queries": num_queries,
            "num_queries_with_labels": num_queries_with_labels,
            "avg_labels_per_case": 0.0,
            "per_n": {str(n): {"precision": 0.0, "recall": 0.0, "f1": 0.0} for n in article_n_values},
        }
    else:
        macro_metrics = {
            "num_queries": num_queries,
            "num_queries_with_labels": num_queries_with_labels,
            "avg_labels_per_case": avg_labels_den / float(num_queries) if num_queries else 0.0,
            "per_n": {},
        }
        for n in article_n_values:
            macro_metrics["per_n"][str(n)] = {
                "precision": prec_sum[n] / num_queries_with_labels,
                "recall": rec_sum[n] / num_queries_with_labels,
                "f1": f1_sum[n] / num_queries_with_labels,
            }
    
    # Chunk-level recall
    chunk_recall = {str(chunk_k): chunk_recall_at_k[chunk_k] / num_queries_with_labels if num_queries_with_labels > 0 else 0.0}
    
    return macro_metrics, latencies_ms, chunk_recall


def summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def load_phase3_metrics() -> Dict | None:
    """Load Phase 3 test metrics for comparison."""
    if not PHASE3_METRICS_PATH.exists():
        return None
    with open(PHASE3_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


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

    parser = argparse.ArgumentParser(description="Chunk-level retrieval evaluation")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--chunk_k", type=int, nargs="+", default=[500], help="Retrieve top K chunks (500 for better recall)")
    parser.add_argument("--article_n", type=int, nargs="+", default=[5, 10, 15, 20], help="Keep top N articles")
    parser.add_argument("--max_cases_test", type=int, default=None)
    parser.add_argument("--no_query_expansion", action="store_true", help="Disable legal-term query expansion")
    parser.add_argument("--recall_experiment", action="store_true", help="Run controlled recall experiment with chunk_k=[100,300,500]")
    args = parser.parse_args()
    
    set_seeds()
    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    EXP_DIR.mkdir(parents=True, exist_ok=True)

    # Load chunk index
    index, id_mapping, cfg, dim, model_path = load_chunk_index_and_mapping()
    if device == "cuda":
        try:
            import torch
            gpu_id = int(torch.cuda.current_device())
        except Exception:
            gpu_id = 0
        index = _faiss_cpu_to_gpu(index, gpu_id)
    
    # Load model
    model = load_embedding_model(model_path, device=device)
    
    # If recall experiment mode, override chunk_k values
    if args.recall_experiment:
        chunk_k_values = [100, 300, 500]
        logger.info("Running controlled recall experiment with chunk_k=%s", chunk_k_values)
    else:
        chunk_k_values = args.chunk_k
    
    query_expansion = not args.no_query_expansion
    logger.info("Query expansion: %s", query_expansion)

    # Evaluate for each chunk_k value
    all_results = {}
    for chunk_k in chunk_k_values:
        logger.info("=" * 60)
        logger.info("Evaluating with chunk_k=%d", chunk_k)
        logger.info("=" * 60)
        
        test_metrics, test_lat, chunk_recall = evaluate_split(
            "test",
            index,
            id_mapping,
            model,
            chunk_k=chunk_k,
            article_n_values=args.article_n,
            max_cases=args.max_cases_test,
            query_expansion=query_expansion,
        )
        
        test_metrics["latency_ms"] = summarize_latencies(test_lat)
        test_metrics["chunk_recall_at_k"] = chunk_recall
        test_metrics["chunk_k"] = chunk_k
        
        all_results[str(chunk_k)] = test_metrics
        
        # Report Macro F1@20 for this chunk_k
        macro_f1_20 = test_metrics["per_n"]["20"]["f1"]
        logger.info("Macro F1@20 for chunk_k=%d: %.4f", chunk_k, macro_f1_20)
    
    # Save results
    if len(chunk_k_values) == 1:
        # Single chunk_k: save to original path
        with open(CHUNK_EVAL_PATH, "w", encoding="utf-8") as f:
            json.dump(all_results[str(chunk_k_values[0])], f, indent=2)
        logger.info("Saved chunk-level evaluation to %s", CHUNK_EVAL_PATH)
    else:
        # Multiple chunk_k: save to recall experiment path
        recall_exp_path = EXP_DIR / "chunk_recall_experiment.json"
        with open(recall_exp_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        logger.info("Saved recall experiment results to %s", recall_exp_path)
        
        # Print summary table
        print("\n" + "=" * 60)
        print("CONTROLLED RECALL EXPERIMENT RESULTS")
        print("=" * 60)
        print(f"{'chunk_k':<15} {'Macro F1@20':<15} {'P@20':<15} {'R@20':<15}")
        print("-" * 60)
        for chunk_k in sorted(chunk_k_values):
            metrics = all_results[str(chunk_k)]
            f1_20 = metrics["per_n"]["20"]["f1"]
            p_20 = metrics["per_n"]["20"]["precision"]
            r_20 = metrics["per_n"]["20"]["recall"]
            print(f"{chunk_k:<15} {f1_20:<15.4f} {p_20:<15.4f} {r_20:<15.4f}")
        print("=" * 60)
    
    # Load Phase 3 for comparison
    phase3 = load_phase3_metrics()
    
    # Print comparison
    print("\n" + "=" * 60)
    print("PHASE 3 vs PHASE 4 Comparison")
    print("=" * 60)
    print(f"{'Metric':<20} {'Phase 3':<15} {'Phase 4':<15} {'Improvement':<15}")
    print("-" * 60)
    
    if phase3:
        phase3_all_k = phase3.get("metrics_all_k", {}).get("per_k", {})
        phase3_k = phase3.get("locked_k", 20)
        
        # Compare at common K values: 5, 10, 15, 20
        for n in [5, 10, 15, 20]:
            if str(n) not in test_metrics["per_n"]:
                continue
            phase4_metrics = test_metrics["per_n"][str(n)]
            phase3_metrics = phase3_all_k.get(str(n), {})
            
            phase3_p = phase3_metrics.get("precision", 0.0)
            phase3_r = phase3_metrics.get("recall", 0.0)
            phase3_f = phase3_metrics.get("f1", 0.0)
            
            phase4_p = phase4_metrics["precision"]
            phase4_r = phase4_metrics["recall"]
            phase4_f = phase4_metrics["f1"]
            
            print(f"P@{n:<15} {phase3_p:<15.4f} {phase4_p:<15.4f} {((phase4_p-phase3_p)/phase3_p*100 if phase3_p>0 else 0):>+6.1f}%")
            print(f"R@{n:<15} {phase3_r:<15.4f} {phase4_r:<15.4f} {((phase4_r-phase3_r)/phase3_r*100 if phase3_r>0 else 0):>+6.1f}%")
            print(f"F1@{n:<15} {phase3_f:<15.4f} {phase4_f:<15.4f} {((phase4_f-phase3_f)/phase3_f*100 if phase3_f>0 else 0):>+6.1f}%")
        
        # Macro F1 at locked K
        phase3_locked = phase3.get("locked_metrics", {})
        phase3_macro_f1 = phase3_locked.get("f1", 0.0)
        phase4_macro_f1 = test_metrics["per_n"][str(phase3_k)]["f1"]
        print(f"{'Macro F1':<20} {phase3_macro_f1:<15.4f} {phase4_macro_f1:<15.4f} {((phase4_macro_f1-phase3_macro_f1)/phase3_macro_f1*100 if phase3_macro_f1>0 else 0):>+6.1f}%")
        
        # Micro F1 (approximate: weighted by number of queries)
        # For micro, we'd need per-case TP/FP/FN, but we can approximate with macro for now
        print(f"{'Micro F1':<20} {'N/A':<15} {'N/A':<15} {'N/A':<15}")
    
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
