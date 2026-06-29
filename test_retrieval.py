#!/usr/bin/env python3
"""Test Retrieval System - See actual results"""
import sys
from pathlib import Path
import json
import numpy as np

_faiss_gpu_res = None  # keep reference so GPU index stays valid

print("=" * 70)
print("Loading Retrieval System")
print("=" * 70)

# Load FAISS index (use GPU when available)
try:
    import faiss
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    index_path = "data/processed/embeddings/law_chunk_index.faiss"
    index = faiss.read_index(index_path)
    try:
        global _faiss_gpu_res
        if _faiss_gpu_res is None:
            _faiss_gpu_res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(_faiss_gpu_res, 0, index)
        print(f"✅ FAISS index loaded on GPU: {index.ntotal} vectors, dim={index.d}")
    except Exception:
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        print(f"✅ FAISS index loaded (CPU, ALLOW_CPU_FAISS=1): {index.ntotal} vectors, dim={index.d}")
except Exception as e:
    print(f"❌ Failed to load FAISS: {e}")
    sys.exit(1)

# Load ID mapping
try:
    with open("data/processed/embeddings/law_chunk_id_mapping.json", 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    print(f"✅ ID mapping loaded: {len(mapping)} entries")
except Exception as e:
    print(f"❌ Failed to load mapping: {e}")
    sys.exit(1)

# Load chunks
try:
    chunks = {}
    with open("data/processed/law_chunks.jsonl", 'r', encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            chunks[chunk['chunk_id']] = chunk
    print(f"✅ Chunks loaded: {len(chunks)} chunks\n")
except Exception as e:
    print(f"⚠️  Chunks not loaded: {e}\n")
    chunks = {}

# Load embedding model
try:
    from sentence_transformers import SentenceTransformer
    config_path = Path("data/processed/embeddings/law_chunk_index_config.json")
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
        model_path = config.get('model_path', 'BAAI/bge-m3')
    else:
        model_path = 'BAAI/bge-m3'
    
    print(f"⏳ Loading embedding model: {model_path}")
    try:
        import torch
        _dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        _dev = "cpu"
    model = SentenceTransformer(model_path, device=_dev)
    print(f"✅ Model loaded on {_dev}\n")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Test queries
test_queries = [
    "盗窃罪的量刑标准",
    "合同违约的赔偿责任",
    "交通肇事罪的构成要件"
]

print("=" * 70)
print("Testing Retrieval")
print("=" * 70)

for query_num, query in enumerate(test_queries, 1):
    print(f"\n{'=' * 70}")
    print(f"Query {query_num}/{len(test_queries)}: {query}")
    print('=' * 70)
    
    # Encode query
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    
    # Search
    k = 5
    query_vec = np.array([query_embedding], dtype=np.float32)
    scores, indices = index.search(query_vec, k)
    
    # Display results
    for i, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        # Get mapping info (it's a dict with chunk_id and metadata)
        mapping_info = mapping.get(str(idx))
        
        print(f"\n{'─' * 70}")
        print(f"Result #{i}")
        print(f"{'─' * 70}")
        print(f"Score:        {score:.4f}")
        
        if mapping_info:
            chunk_id = mapping_info.get('chunk_id')
            print(f"Law:          {mapping_info.get('law_name', 'N/A')}")
            print(f"Article:      {mapping_info.get('article_id', 'N/A')}")
            print(f"Chunk ID:     {chunk_id}")
            
            # Get full text from chunks if available
            if chunk_id and chunk_id in chunks:
                chunk = chunks[chunk_id]
                print(f"\nText:")
                text = chunk.get('text', '')
                print(text[:250] + ('...' if len(text) > 250 else ''))
            else:
                print(f"\n(Full text not available)")
        else:
            print(f"Index:        {idx} (mapping not found)")

print("\n" + "=" * 70)
print("✅ Retrieval test complete!")
print("=" * 70)
