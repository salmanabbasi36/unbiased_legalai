"""
Build FAISS index over law articles only.
- Data: ONLY data/processed/law_articles/law_articles.jsonl (no CAIL, no labels).
- One vector per article; no chunking.
- IndexFlatIP with normalized embeddings (cosine via inner product).
- Reproducible: fixed seeds, deterministic encoding.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Reproducibility: set before importing torch/transformers
RANDOM_SEED = 42
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # deterministic CUDA if used
# Offline / air-gapped operation (avoid Hugging Face network access)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
LAW_ARTICLES_PATH = REPO_ROOT / "data" / "processed" / "law_articles" / "law_articles.jsonl"
EMBEDDINGS_DIR = REPO_ROOT / "data" / "processed" / "embeddings"
FAISS_INDEX_PATH = EMBEDDINGS_DIR / "faiss_index.bin"
ID_MAPPING_PATH = EMBEDDINGS_DIR / "id_mapping.json"
CONFIG_PATH = EMBEDDINGS_DIR / "index_config.json"
REPORT_PATH = EMBEDDINGS_DIR / "index_report.txt"

# Prefer strong local Chinese embedding model(s) (no internet required).
# If you need to override, pass --model_path.
DEFAULT_LOCAL_MODEL_CANDIDATES = [
    "/home/share/models/modelscope/BAAI/bge-m3",
    "/home/share/models/huggingface/BAAI/bge-large-zh-v1.5",
    "/home/share/models/huggingface/BAAI/bge-base-zh-v1.5",
]
# Metadata only (not used for downloading when offline)
EMBEDDING_MODEL_ID = "BAAI/bge-m3 (local)"  # recorded in config/report
EMBEDDING_DIM = 1024  # verified at runtime; may differ by model


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        # Maximize determinism in inference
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


def load_articles(path: Path) -> list[dict]:
    """Load law articles from JSONL. No CAIL, no labels."""
    articles = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            articles.append(json.loads(line))
    return articles


def resolve_model_path(preferred: str | None) -> str:
    """Resolve a local SentenceTransformer model path (offline).

    Order:
    - explicit preferred path (must exist)
    - known shared locations in DEFAULT_LOCAL_MODEL_CANDIDATES
    """
    if preferred:
        p = Path(preferred).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"--model_path does not exist: {p}")
        return str(p)

    for candidate in DEFAULT_LOCAL_MODEL_CANDIDATES:
        p = Path(candidate)
        if p.exists():
            return str(p)

    raise FileNotFoundError(
        "No local embedding model found. Provide --model_path pointing to a local "
        "SentenceTransformer model directory (with modules.json). Tried:\n- "
        + "\n- ".join(DEFAULT_LOCAL_MODEL_CANDIDATES)
    )


def encode_deterministic(
    texts: list[str],
    model_name_or_path: str,
    device: str,
    batch_size: int = 64,
    max_seq_length: int = 512,
) -> tuple[np.ndarray, int]:
    """Encode texts with sentence-transformers; deterministic (eval mode, seeds set).
    Returns (embeddings, dimension).
    """
    from sentence_transformers import SentenceTransformer

    set_seeds()
    model = SentenceTransformer(model_name_or_path, device=device)
    model.eval()
    model.max_seq_length = max_seq_length
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    emb = np.asarray(embeddings, dtype=np.float32)
    dim = emb.shape[1]
    return emb, dim


def build_and_save(
    articles_path: Path,
    out_dir: Path,
    index_path: Path,
    mapping_path: Path,
    config_path: Path,
    report_path: Path,
    model_path: str,
    model_id_for_logging: str,
    embedding_dim: int,
    device: str,
    batch_size: int = 64,
    max_seq_length: int = 512,
    max_articles: int | None = None,
    use_faiss_gpu: bool = False,
    faiss_gpu_id: int = 0,
) -> None:
    """Load articles, encode, build FAISS IndexFlatIP, save artifacts."""
    import faiss

    set_seeds()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load only law articles
    logger.info("Loading articles from %s", articles_path)
    articles = load_articles(articles_path)
    if max_articles is not None:
        articles = articles[: max_articles]
    n = len(articles)
    if n == 0:
        raise ValueError(f"No articles found in {articles_path}")
    logger.info("Loaded %d articles", n)

    # 2) Build id -> metadata (vector_id = row index)
    id_mapping = {}
    texts = []
    for idx, art in enumerate(articles):
        id_mapping[str(idx)] = {
            "law_id": art.get("law_id", ""),
            "law_name": art.get("law_name", ""),
            "article_id": art.get("article_id", ""),
            "text": art.get("text", ""),
        }
        texts.append(art.get("text", "") or "")

    # 3) Encode (normalize inside encode for cosine)
    logger.info("Encoding with local model path: %s", model_path)
    embeddings, actual_dim = encode_deterministic(
        texts,
        model_path,
        device=device,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
    )
    if actual_dim != embedding_dim:
        logger.warning("Model dim %d != expected %d; using %d", actual_dim, embedding_dim, actual_dim)
        embedding_dim = actual_dim
    # Ensure normalized for IndexFlatIP (cosine)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    assert embeddings.shape == (n, embedding_dim), (embeddings.shape, (n, embedding_dim))

    # 4) FAISS IndexFlatIP (build on GPU when requested and available)
    if use_faiss_gpu:
        try:
            res = faiss.StandardGpuResources()
            index_cpu = faiss.IndexFlatIP(embedding_dim)
            index_gpu = faiss.index_cpu_to_gpu(res, faiss_gpu_id, index_cpu)
            index_gpu.add(embeddings)
            index = faiss.index_gpu_to_cpu(index_gpu)
            logger.info("FAISS index built on GPU (gpu_id=%d), copied to CPU for saving", faiss_gpu_id)
        except Exception as e:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from gpu_utils import require_faiss_gpu_on_failure
            require_faiss_gpu_on_failure()
            logger.warning("FAISS GPU build failed (%s), using CPU (ALLOW_CPU_FAISS=1).", e)
            index = faiss.IndexFlatIP(embedding_dim)
            index.add(embeddings)
    else:
        index = faiss.IndexFlatIP(embedding_dim)
        index.add(embeddings)
    assert index.ntotal == n

    # 5) Save
    faiss.write_index(index, str(index_path))
    logger.info("Wrote FAISS index to %s", index_path)

    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(id_mapping, f, ensure_ascii=False, indent=2)
    logger.info("Wrote ID mapping to %s", mapping_path)

    now = datetime.now(timezone.utc).isoformat()
    config = {
        "embedding_model": model_id_for_logging,
        "embedding_model_path": model_path,
        "embedding_dim": embedding_dim,
        "index_type": "IndexFlatIP",
        "normalized": True,
        "num_vectors": n,
        "max_articles_limit": max_articles,  # None = full run
        "batch_size": batch_size,
        "max_seq_length": max_seq_length,
        "random_seed": RANDOM_SEED,
        "device": device,
        "hf_offline": True,
        "created_at": now,
        "data_source": str(articles_path),
        "notes": "Article-level index; one vector per law article; no CAIL data.",
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Wrote config to %s", config_path)

    report_lines = [
        "FAISS Index Report (Law Articles Backbone)",
        "=" * 50,
        f"Date: {now}",
        f"Articles indexed: {n}",
        f"Embedding dimension: {embedding_dim}",
        f"Index type: IndexFlatIP",
        f"Embedding model: {model_id_for_logging}",
        f"Embedding model path: {model_path}",
        f"Normalized: True (cosine = inner product)",
        "",
        "Outputs:",
        f"  Index: {index_path.name}",
        f"  ID mapping: {mapping_path.name}",
        f"  Config: {config_path.name}",
        f"  Report: {report_path.name}",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Wrote report to %s", report_path)
    for line in report_lines:
        print(line)


def main() -> int:
    import argparse
    try:
        import torch  # used only to pick a sensible default device
        _has_cuda = torch.cuda.is_available()
    except Exception:
        _has_cuda = False
    parser = argparse.ArgumentParser(description="Build FAISS index over law articles only.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Local SentenceTransformer model directory (offline). If omitted, auto-detects from shared paths.",
    )
    parser.add_argument(
        "--max_articles",
        type=int,
        default=None,
        help="If set, index only first N articles (for quick verification).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if _has_cuda else "cpu",
        choices=["cpu", "cuda"],
        help="Encoding device. Use 'cpu' for maximum determinism; 'cuda' for speed (determinism best-effort).",
    )
    parser.add_argument("--gpu", action="store_true", help="Build FAISS index on GPU (faster), then save CPU index.")
    parser.add_argument("--no-gpu", dest="no_faiss_gpu", action="store_true", help="Disable FAISS GPU build even when available.")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU device id for FAISS build (default: 0).")
    args = parser.parse_args()
    use_faiss_gpu = args.gpu or (_has_cuda and not getattr(args, "no_faiss_gpu", False))
    if not LAW_ARTICLES_PATH.exists():
        logger.error("Law articles not found: %s", LAW_ARTICLES_PATH)
        return 1
    model_path = resolve_model_path(args.model_path)
    if args.max_articles is not None:
        logger.info("Limiting to first %d articles (verification mode)", args.max_articles)
    build_and_save(
        articles_path=LAW_ARTICLES_PATH,
        out_dir=EMBEDDINGS_DIR,
        index_path=FAISS_INDEX_PATH,
        mapping_path=ID_MAPPING_PATH,
        config_path=CONFIG_PATH,
        report_path=REPORT_PATH,
        model_path=model_path,
        model_id_for_logging=EMBEDDING_MODEL_ID,
        embedding_dim=EMBEDDING_DIM,
        device=args.device,
        max_articles=args.max_articles,
        use_faiss_gpu=use_faiss_gpu,
        faiss_gpu_id=args.gpu_id,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
