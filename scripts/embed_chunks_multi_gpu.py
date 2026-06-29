"""
Multi-GPU embedding of CAIL criminal corpus chunks.

Builds separate FAISS indexes for precedents and statutes. Config-driven paths.
GPU mandatory. Run once per corpus: --corpus precedents, then --corpus statutes.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import yaml

# Offline mode
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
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
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def detect_gpus() -> List[int]:
    """Detect available GPU devices."""
    import torch
    if not torch.cuda.is_available():
        return []
    num_gpus = torch.cuda.device_count()
    logger.info("Detected %d GPU(s)", num_gpus)
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        logger.info("  GPU %d: %s (%.1f GB)", i, props.name, props.total_memory / 1e9)
    return list(range(num_gpus))


def load_chunks(path: str | Path) -> List[dict]:
    """Load chunks from JSONL. Text from 'text' or 'chunk_text'."""
    path = Path(path) if not isinstance(path, Path) else path
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def encode_chunks_multi_gpu(
    chunks: List[dict],
    model_path: str,
    gpu_ids: List[int],
    batch_size: int = 64,
    max_seq_length: int = 512,
    use_fp16: bool = True,
    encoder_type: str = "sentence_transformer",
    text_key: str = "text",
) -> np.ndarray:
    """Encode chunks using shared embedding loader."""
    _scripts_dir = Path(__file__).resolve().parent
    if str(_scripts_dir) not in sys.path:
        sys.path.insert(0, str(_scripts_dir))
    from embedding_utils import load_embedding_model

    set_seeds()

    device = f"cuda:{gpu_ids[0]}" if gpu_ids else "cpu"
    if not gpu_ids:
        logger.info("Encoding on CPU")
    else:
        logger.info("Encoding on GPU: %s", device)

    model = load_embedding_model(model_path, device=device, encoder_type=encoder_type)
    model.max_seq_length = max_seq_length

    if use_fp16 and device != "cpu" and encoder_type == "sentence_transformer":
        try:
            model = model.half()
            logger.info("Using FP16 precision")
        except Exception as e:
            logger.warning("FP16 not available: %s", e)

    texts = [c.get(text_key) or c.get("chunk_text") or "" for c in chunks]
    effective_batch = batch_size * max(1, len(gpu_ids))

    logger.info("Encoding %d chunks (batch_size=%d, max_seq_length=%d)", len(texts), effective_batch, max_seq_length)
    start = time.time()

    embeddings = model.encode(
        texts,
        batch_size=effective_batch,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    elapsed = time.time() - start
    logger.info("Encoding completed in %.1f seconds (%.1f chunks/sec)", elapsed, len(texts) / elapsed if elapsed > 0 else 0)

    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms

    return emb


def main() -> int:
    import argparse
    import torch
    import faiss

    assert torch.cuda.is_available(), (
        "[FATAL] CUDA not available. Embedding requires GPU. Check nvidia-smi."
    )
    logger.info("GPUs available: %d", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        logger.info("  GPU %d: %s, %.1fGB", i, props.name, props.total_memory / 1e9)

    parser = argparse.ArgumentParser(description="Multi-GPU embedding of precedent/statute chunks")
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument(
        "--corpus",
        choices=["precedents", "statutes"],
        required=True,
        help="Which corpus to embed. Run separately for each."
    )
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--encoder_type", type=str, default="sentence_transformer", choices=("sentence_transformer", "hf"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_seq_length", type=int, default=None, help="Override (default: 1024 precedents, 512 statutes)")
    parser.add_argument("--no_fp16", action="store_true")
    args = parser.parse_args()

    set_seeds(RANDOM_SEED)
    cfg = load_config(args.config)

    if args.corpus == "precedents":
        chunk_file = cfg["data"]["chunks_precedents"]
        index_file = cfg["indexes"]["faiss_precedents"]
        meta_file = cfg["indexes"]["faiss_precedents_meta"]
        max_seq_len = args.max_seq_length or 1024
        logger.info("Embedding PRECEDENT corpus (CAIL criminal cases)")
    else:
        chunk_file = cfg["data"]["chunks_statutes"]
        index_file = cfg["indexes"]["faiss_statutes"]
        meta_file = cfg["indexes"]["faiss_statutes_meta"]
        max_seq_len = args.max_seq_length or 512
        logger.info("Embedding STATUTE corpus (article references)")

    if not os.path.isabs(chunk_file):
        chunk_file = os.path.join(REPO_ROOT, chunk_file)
    if not os.path.isabs(index_file):
        index_file = os.path.join(REPO_ROOT, index_file)
    if not os.path.isabs(meta_file):
        meta_file = os.path.join(REPO_ROOT, meta_file)

    model_path = args.model_path or cfg["models"]["embedder"]

    # Backup existing
    for path in [index_file, meta_file]:
        if os.path.exists(path):
            backup = path + ".BACKUP"
            shutil.move(path, backup)
            logger.info("Existing file backed up: %s", backup)

    os.makedirs(os.path.dirname(index_file), exist_ok=True)

    chunks = load_chunks(chunk_file)
    logger.info("Loaded %d chunks from %s", len(chunks), chunk_file)

    gpu_ids = detect_gpus()
    if not gpu_ids:
        raise RuntimeError("[FATAL] No GPUs detected. Embedding requires GPU.")

    embeddings = encode_chunks_multi_gpu(
        chunks,
        model_path,
        gpu_ids,
        batch_size=args.batch_size,
        max_seq_length=max_seq_len,
        use_fp16=not args.no_fp16,
        encoder_type=args.encoder_type,
        text_key="text",
    )

    n, dim = embeddings.shape
    embeddings = embeddings.astype(np.float32)

    use_faiss_gpu = False
    try:
        res = faiss.StandardGpuResources()
        gpu_id = 0
        use_faiss_gpu = True
    except Exception:
        res = None
        gpu_id = 0

    if use_faiss_gpu and res is not None:
        try:
            if n > 100_000:
                nlist = min(256, int(n ** 0.5))
                quantizer = faiss.IndexFlatIP(dim)
                index_cpu = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
                index_cpu.train(embeddings)
                index_cpu.nprobe = 32
                index_gpu = faiss.index_cpu_to_gpu(res, gpu_id, index_cpu)
                index_gpu.add(embeddings)
                index = faiss.index_gpu_to_cpu(index_gpu)
                logger.info("IVFFlat index built on GPU: %d vectors, nlist=%d, nprobe=32", n, nlist)
            else:
                index_cpu = faiss.IndexFlatIP(dim)
                index_gpu = faiss.index_cpu_to_gpu(res, gpu_id, index_cpu)
                index_gpu.add(embeddings)
                index = faiss.index_gpu_to_cpu(index_gpu)
                logger.info("FlatIP index built on GPU: %d vectors", n)
        except Exception as e:
            import sys
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
            from gpu_utils import require_faiss_gpu_on_failure
            require_faiss_gpu_on_failure()
            logger.warning("FAISS GPU build failed (%s), falling back to CPU (ALLOW_CPU_FAISS=1).", e)
            use_faiss_gpu = False

    if not use_faiss_gpu:
        if n > 100_000:
            nlist = min(256, int(n ** 0.5))
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.nprobe = 32
            index.add(embeddings)
            logger.info("IVFFlat index (CPU): %d vectors, nlist=%d, nprobe=32", n, nlist)
        else:
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            logger.info("FlatIP index (CPU): %d vectors", n)

    faiss.write_index(index, index_file)
    logger.info("Saved FAISS index to %s", index_file)

    with open(meta_file, 'w') as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    logger.info("Saved chunk metadata to %s", meta_file)

    # Sanity check
    logger.info("[SANITY CHECK] Top-1 retrieval for 5 sample queries:")
    from embedding_utils import load_embedding_model
    model = load_embedding_model(model_path, device="cuda:0", encoder_type=args.encoder_type)
    model.max_seq_length = max_seq_len
    test_queries = ["故意杀人", "贩卖毒品", "盗窃罪", "诈骗罪", "强奸罪"]
    for q in test_queries:
        q_emb = model.encode([q], normalize_embeddings=True, convert_to_numpy=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)
        nq = np.linalg.norm(q_emb, axis=1, keepdims=True)
        nq[nq == 0] = 1.0
        q_emb = q_emb / nq
        D, I = index.search(q_emb, 1)
        if I[0][0] >= 0:
            chunk = chunks[I[0][0]]
            chunk_id = chunk.get("chunk_id") or chunk.get("article_id") or "unknown"
            logger.info("  '%s' -> chunk_id=%s, score=%.3f", q, chunk_id, float(D[0][0]))
    logger.info("[SANITY CHECK COMPLETE]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
