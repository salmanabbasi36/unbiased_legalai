"""
Phase 4: Build FAISS index for chunk-level retrieval.

Creates a separate index from article-level index.
Uses IndexFlatIP with normalized embeddings.
Optional: build on GPU for faster add, then save CPU index.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = REPO_ROOT / "data" / "processed" / "embeddings"
CHUNK_EMBEDDINGS_PATH = EMB_DIR / "law_chunk_embeddings.npy"
CHUNK_METADATA_PATH = EMB_DIR / "law_chunk_metadata.json"
CHUNK_INDEX_PATH = EMB_DIR / "law_chunk_index.faiss"
CHUNK_ID_MAPPING_PATH = EMB_DIR / "law_chunk_id_mapping.json"
CHUNK_INDEX_CONFIG_PATH = EMB_DIR / "law_chunk_index_config.json"

RANDOM_SEED = 42


def main() -> int:
    import argparse
    from datetime import datetime, timezone

    import faiss
    try:
        import torch
        _cuda_available = torch.cuda.is_available()
    except Exception:
        _cuda_available = False

    parser = argparse.ArgumentParser(description="Build FAISS chunk index (optionally on GPU).")
    parser.add_argument("--gpu", action="store_true", default=_cuda_available, help="Build index on GPU (faster add), then save CPU index (default: True when CUDA available)")
    parser.add_argument("--no-gpu", dest="no_gpu", action="store_true", help="Force CPU build even when CUDA available")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU device id when --gpu (default: 0)")
    args = parser.parse_args()
    use_gpu = (args.gpu or _cuda_available) and not getattr(args, "no_gpu", False)

    logger.info("Loading chunk embeddings from %s", CHUNK_EMBEDDINGS_PATH)
    embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
    logger.info("Embeddings shape: %s", embeddings.shape)

    logger.info("Loading chunk metadata from %s", CHUNK_METADATA_PATH)
    with open(CHUNK_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    num_chunks = embeddings.shape[0]
    dim = embeddings.shape[1]

    # Ensure normalized
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    embeddings = embeddings.astype(np.float32)

    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index_cpu = faiss.IndexFlatIP(dim)
            index_gpu = faiss.index_cpu_to_gpu(res, args.gpu_id, index_cpu)
            logger.info("Building FAISS IndexFlatIP on GPU %d (dim=%d)", args.gpu_id, dim)
            index_gpu.add(embeddings)
            index = faiss.index_gpu_to_cpu(index_gpu)
            logger.info("Index built on GPU, copied to CPU for saving")
        except Exception as e:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from gpu_utils import require_faiss_gpu_on_failure
            require_faiss_gpu_on_failure()
            logger.warning("GPU build failed (%s), falling back to CPU (ALLOW_CPU_FAISS=1).", e)
            use_gpu = False
    if not use_gpu:
        logger.info("Building FAISS IndexFlatIP on CPU (dim=%d)", dim)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

    assert index.ntotal == num_chunks
    logger.info("Index built: %d vectors", index.ntotal)

    # Save index (always CPU so eval can load with or without GPU)
    faiss.write_index(index, str(CHUNK_INDEX_PATH))
    logger.info("Saved index to %s", CHUNK_INDEX_PATH)
    
    # Create ID mapping (vector_id -> chunk metadata)
    id_mapping = {}
    for idx, chunk_info in enumerate(metadata["chunks"]):
        id_mapping[str(idx)] = {
            "chunk_id": chunk_info["chunk_id"],
            "article_id": chunk_info["article_id"],
            "law_id": chunk_info["law_id"],
            "law_name": chunk_info["law_name"],
            "position_in_article": chunk_info["position_in_article"],
        }
    
    with open(CHUNK_ID_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(id_mapping, f, ensure_ascii=False, indent=2)
    logger.info("Saved ID mapping to %s", CHUNK_ID_MAPPING_PATH)
    
    # Save config (encoder_type and max_seq_length for eval loader)
    now = datetime.now(timezone.utc).isoformat()
    config = {
        "index_type": "IndexFlatIP",
        "normalized": True,
        "num_vectors": num_chunks,
        "embedding_dim": dim,
        "model_path": metadata["model_path"],
        "encoder_type": metadata.get("encoder_type", "sentence_transformer"),
        "max_seq_length": metadata.get("max_seq_length", 512),
        "gpu_count": metadata.get("gpu_count", 0),
        "random_seed": RANDOM_SEED,
        "created_at": now,
        "note": "Chunk-level index (separate from article-level index)",
    }
    
    with open(CHUNK_INDEX_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Saved config to %s", CHUNK_INDEX_CONFIG_PATH)
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
