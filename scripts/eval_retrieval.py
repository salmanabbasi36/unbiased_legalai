"""
Phase 3: Leakage-safe retrieval & evaluation over CAIL using a prebuilt FAISS index.

Key guarantees:
- Uses ONLY the existing FAISS index + id_mapping from law articles.
- Uses the SAME embedding model and normalization as indexing (no retraining / re-embedding).
- Queries use ONLY the CAIL `fact` field.
- Precision@K, Recall@K, F1@K with macro-averaging; K selected on dev only.
- Train: sanity check only; Dev: choose best K; Test: final locked evaluation.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Offline / leakage-safe defaults (no remote calls; deterministic as far as possible)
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
INDEX_PATH = EMB_DIR / "faiss_index.bin"
ID_MAPPING_PATH = EMB_DIR / "id_mapping.json"
INDEX_CONFIG_PATH = EMB_DIR / "index_config.json"

CAIL_ROOT = REPO_ROOT / "data" / "processed" / "cail_splits"

EXP_DIR = REPO_ROOT / "experiments" / "retrieval_results"
DEV_METRICS_PATH = EXP_DIR / "dev_metrics.json"
TEST_METRICS_PATH = EXP_DIR / "test_metrics.json"
PER_CASE_RESULTS_PATH = EXP_DIR / "per_case_results.jsonl"
EVAL_CONFIG_PATH = EXP_DIR / "eval_config.json"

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
        logger.info("FAISS index moved to GPU (gpu_id=%d)", gpu_id)
        return gpu_index
    except Exception as e:
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        logger.warning("FAISS GPU transfer failed (%s), using CPU index (ALLOW_CPU_FAISS=1).", e)
        return cpu_index


def set_seeds(seed: int = RANDOM_SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_index_and_mapping():
    import faiss

    if not INDEX_PATH.exists() or not ID_MAPPING_PATH.exists() or not INDEX_CONFIG_PATH.exists():
        raise FileNotFoundError(
            "FAISS index, id_mapping, or index_config missing. "
            "Expected under data/processed/embeddings/."
        )
    logger.info("Loading FAISS index from %s", INDEX_PATH)
    index = faiss.read_index(str(INDEX_PATH))
    logger.info("Loading ID mapping from %s", ID_MAPPING_PATH)
    with open(ID_MAPPING_PATH, "r", encoding="utf-8") as f:
        id_mapping = json.load(f)
    with open(INDEX_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dim = cfg["embedding_dim"]
    model_path = cfg["embedding_model_path"]
    num_vectors = cfg["num_vectors"]
    if index.ntotal != num_vectors:
        logger.warning("Index.ntotal (%d) != config.num_vectors (%d)", index.ntotal, num_vectors)
    return index, id_mapping, cfg, dim, model_path


def load_embedding_model(model_path: str, device: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading SentenceTransformer from local path: %s (device=%s)", model_path, device)
    model = SentenceTransformer(model_path, device=device)
    model.eval()
    return model


def encode_queries(
    model,
    texts: Sequence[str],
    batch_size: int = 64,
    max_seq_length: int = 512,
) -> np.ndarray:
    """Encode queries with the same normalization as indexing."""
    model.max_seq_length = max_seq_length
    # First-level normalization inside SentenceTransformer
    emb = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    # Extra safety: enforce L2 norm 1.0 (same as index build code)
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    return emb


def iter_cail_cases(split: str) -> Tuple[Dict, int]:
    """Yield CAIL cases across civil + criminal for a given split."""
    assert split in {"train", "dev", "test"}
    total = 0
    for domain in ("civil", "criminal"):
        path = CAIL_ROOT / domain / f"{split}.jsonl"
        if not path.exists():
            logger.warning("Missing CAIL split file: %s", path)
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total += 1
                yield json.loads(line), total


def labels_to_article_ids(labels: Sequence[str]) -> List[str]:
    """Map CAIL labels -> canonical article_id strings for comparison.

    CAIL labels look like: "<law_title>||<article_ref>" where article_ref is in Chinese numerals,
    e.g., "二百六十四". Our law_articles article_id is typically "第二百六十四条".
    We construct a small set of canonical variants and compare by exact string match.
    """
    out: set[str] = set()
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


@dataclass
class PerCaseMetrics:
    precision: Dict[int, float]
    recall: Dict[int, float]
    f1: Dict[int, float]


def compute_metrics_for_case(
    retrieved_article_ids: List[str],
    gt_article_ids: List[str],
    k_values: Sequence[int],
) -> PerCaseMetrics:
    gt_set = set(gt_article_ids)
    if not gt_set:
        # Cannot define meaningful recall/F1; treat as zero-contribution
        return PerCaseMetrics(
            precision={k: 0.0 for k in k_values},
            recall={k: 0.0 for k in k_values},
            f1={k: 0.0 for k in k_values},
        )
    prec: Dict[int, float] = {}
    rec: Dict[int, float] = {}
    f1: Dict[int, float] = {}
    for k in k_values:
        topk = retrieved_article_ids[:k]
        hit = len(set(topk) & gt_set)
        p = hit / float(k)
        r = hit / float(len(gt_set))
        if p + r > 0:
            f = 2.0 * p * r / (p + r)
        else:
            f = 0.0
        prec[k] = p
        rec[k] = r
        f1[k] = f
    return PerCaseMetrics(precision=prec, recall=rec, f1=f1)


def evaluate_split(
    split: str,
    index,
    id_mapping: Dict[str, Dict],
    model,
    k_values: Sequence[int],
    max_cases: int | None = None,
) -> Tuple[Dict, List[float]]:
    """Evaluate retrieval for a split; return (metrics, per_case_latencies_ms)."""
    k_values = sorted(set(int(k) for k in k_values))
    max_k = max(k_values)

    num_queries = 0
    num_queries_with_labels = 0
    avg_labels_den = 0

    # Macro-averaged metric accumulators
    prec_sum = {k: 0.0 for k in k_values}
    rec_sum = {k: 0.0 for k in k_values}
    f1_sum = {k: 0.0 for k in k_values}

    latencies_ms: List[float] = []

    # Prepare per-case results writer (append mode; caller clears file as needed)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    out_f = open(PER_CASE_RESULTS_PATH, "a", encoding="utf-8")

    import faiss

    logger.info("Evaluating split=%s", split)

    for case, idx in iter_cail_cases(split):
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
        q_emb = encode_queries(model, [fact])
        # FAISS expects shape (n, d)
        distances, neighbors = index.search(q_emb.astype(np.float32), max_k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        neighbor_ids = neighbors[0].tolist()
        retrieved_article_ids: List[str] = []
        retrieved_full: Dict[int, List[Dict]] = {}
        for rank, vid in enumerate(neighbor_ids, start=1):
            vec_id = str(vid)
            meta = id_mapping.get(vec_id)
            if not meta:
                continue
            aid = meta.get("article_id", "")
            retrieved_article_ids.append(aid)
            for k in k_values:
                if rank <= k:
                    retrieved_full.setdefault(k, []).append(
                        {
                            "rank": rank,
                            "vector_id": vec_id,
                            "law_id": meta.get("law_id", ""),
                            "law_name": meta.get("law_name", ""),
                            "article_id": aid,
                        }
                    )

        case_metrics = compute_metrics_for_case(retrieved_article_ids, gt_article_ids, k_values)

        # Accumulate macro sums (over queries with labels)
        if gt_article_ids:
            for k in k_values:
                prec_sum[k] += case_metrics.precision[k]
                rec_sum[k] += case_metrics.recall[k]
                f1_sum[k] += case_metrics.f1[k]

        # Persist per-case result (for analysis/debugging)
        out_obj = {
            "split": split,
            "case_id": case_id,
            "num_labels": len(gt_article_ids),
            "labels_raw": labels,
            "labels_article_ids": gt_article_ids,
            "retrieved": retrieved_full,
            "metrics": {
                str(k): {
                    "precision": case_metrics.precision[k],
                    "recall": case_metrics.recall[k],
                    "f1": case_metrics.f1[k],
                }
                for k in k_values
            },
        }
        out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    out_f.close()

    if num_queries_with_labels == 0:
        logger.warning("No queries with labels for split=%s", split)
        macro_metrics = {
            "num_queries": num_queries,
            "num_queries_with_labels": num_queries_with_labels,
            "avg_labels_per_case": 0.0,
            "per_k": {str(k): {"precision": 0.0, "recall": 0.0, "f1": 0.0} for k in k_values},
        }
    else:
        macro_metrics = {
            "num_queries": num_queries,
            "num_queries_with_labels": num_queries_with_labels,
            "avg_labels_per_case": avg_labels_den / float(num_queries) if num_queries else 0.0,
            "per_k": {},
        }
        for k in k_values:
            macro_metrics["per_k"][str(k)] = {
                "precision": prec_sum[k] / num_queries_with_labels,
                "recall": rec_sum[k] / num_queries_with_labels,
                "f1": f1_sum[k] / num_queries_with_labels,
            }

    return macro_metrics, latencies_ms


def summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def select_best_k_from_dev(dev_metrics: Dict, k_values: Sequence[int]) -> int:
    """Pick K with highest macro F1 on dev; if tie, pick smaller K."""
    best_k = None
    best_f1 = -1.0
    for k in sorted(set(k_values)):
        f1 = dev_metrics["per_k"][str(k)]["f1"]
        if f1 > best_f1 or (f1 == best_f1 and (best_k is None or k < best_k)):
            best_f1 = f1
            best_k = k
    assert best_k is not None
    return best_k


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Leakage-safe retrieval & evaluation over CAIL using a prebuilt FAISS index."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Encoding device for queries (no effect on index).",
    )
    parser.add_argument(
        "--k_values",
        type=int,
        nargs="+",
        default=[1, 5, 10, 15, 20],
        help="K values for Precision@K / Recall@K / F1@K.",
    )
    parser.add_argument(
        "--max_cases_train",
        type=int,
        default=None,
        help="Optional cap on number of train queries (sanity check only).",
    )
    parser.add_argument(
        "--max_cases_dev",
        type=int,
        default=None,
        help="Optional cap on dev queries when selecting K.",
    )
    parser.add_argument(
        "--max_cases_test",
        type=int,
        default=None,
        help="Optional cap on test queries (for quick runs).",
    )
    args = parser.parse_args()

    set_seeds()
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    # Reset per-case file for this run
    if PER_CASE_RESULTS_PATH.exists():
        PER_CASE_RESULTS_PATH.unlink()

    # Load index + mapping + config
    index, id_mapping, cfg, dim, model_path = load_index_and_mapping()
    if args.device == "cuda":
        try:
            import torch
            gpu_id = int(torch.cuda.current_device())
        except Exception:
            gpu_id = 0
        index = _faiss_cpu_to_gpu(index, gpu_id)

    # Load embedding model (same as indexing)
    model = load_embedding_model(model_path, device=args.device)

    k_values = sorted(set(args.k_values))
    logger.info("K values: %s", k_values)

    all_latency_stats = {}

    # 1) Optional train sanity check
    train_metrics, train_lat = evaluate_split(
        "train", index, id_mapping, model, k_values, max_cases=args.max_cases_train
    )
    all_latency_stats["train"] = summarize_latencies(train_lat)
    logger.info("Train sanity check completed (queries: %d)", train_metrics["num_queries"])

    # 2) Dev: select best K based on macro F1
    dev_metrics, dev_lat = evaluate_split(
        "dev", index, id_mapping, model, k_values, max_cases=args.max_cases_dev
    )
    all_latency_stats["dev"] = summarize_latencies(dev_lat)
    best_k = select_best_k_from_dev(dev_metrics, k_values)
    logger.info("Best K on dev (macro F1): %d", best_k)

    # 3) Test: final locked results (do NOT change K here)
    test_metrics_all_k, test_lat = evaluate_split(
        "test", index, id_mapping, model, k_values, max_cases=args.max_cases_test
    )
    all_latency_stats["test"] = summarize_latencies(test_lat)

    # Attach latency info
    dev_metrics["latency_ms"] = all_latency_stats["dev"]
    test_metrics_all_k["latency_ms"] = all_latency_stats["test"]

    # Persist metrics
    DEV_METRICS_PATH.write_text(json.dumps(dev_metrics, indent=2), encoding="utf-8")

    # For test, also record which K is considered "locked" for reporting
    test_out = {
        "metrics_all_k": test_metrics_all_k,
        "locked_k": best_k,
        "locked_metrics": test_metrics_all_k["per_k"][str(best_k)],
    }
    TEST_METRICS_PATH.write_text(json.dumps(test_out, indent=2), encoding="utf-8")

    # Evaluation config for reproducibility
    eval_cfg = {
        "k_values": k_values,
        "locked_k": best_k,
        "random_seed": RANDOM_SEED,
        "device": args.device,
        "index_path": str(INDEX_PATH),
        "id_mapping_path": str(ID_MAPPING_PATH),
        "index_config_path": str(INDEX_CONFIG_PATH),
        "cail_root": str(CAIL_ROOT),
        "max_cases_train": args.max_cases_train,
        "max_cases_dev": args.max_cases_dev,
        "max_cases_test": args.max_cases_test,
        "note": "Train used for sanity only; dev for K selection; test for final locked results.",
    }
    EVAL_CONFIG_PATH.write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")

    logger.info("Dev metrics written to %s", DEV_METRICS_PATH)
    logger.info("Test metrics (with locked K) written to %s", TEST_METRICS_PATH)
    logger.info("Per-case results written to %s", PER_CASE_RESULTS_PATH)
    logger.info("Eval config written to %s", EVAL_CONFIG_PATH)

    # Print concise dev metrics table
    print("\nDev macro-averaged metrics:")
    for k in k_values:
        m = dev_metrics["per_k"][str(k)]
        print(
            f"K={k:2d}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
        )
    print(f"\nBest K on dev (macro F1): {best_k}")
    print(
        f"Locked test metrics at K={best_k}: "
        f"P={test_out['locked_metrics']['precision']:.4f}, "
        f"R={test_out['locked_metrics']['recall']:.4f}, "
        f"F1={test_out['locked_metrics']['f1']:.4f}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

