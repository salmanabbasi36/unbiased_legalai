#!/usr/bin/env python3
"""
Evaluate Retrieval System with F1 Score
"""

import sys
from pathlib import Path
import json
import numpy as np

TOP_K = 20

_faiss_gpu_res = None  # keep reference so GPU index stays valid

print("=" * 70)
print("Loading Retrieval System")
print("=" * 70)

# =========================
# Load FAISS (use GPU when available)
# =========================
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

# =========================
# Load Mapping
# =========================
try:
    with open("data/processed/embeddings/law_chunk_id_mapping.json", 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    print(f"✅ ID mapping loaded: {len(mapping)} entries")
except Exception as e:
    print(f"❌ Failed to load mapping: {e}")
    sys.exit(1)

# =========================
# Load Model
# =========================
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

# =========================
# Metric Function
# =========================
def compute_f1_at_k(retrieved, relevant, k=20):
    retrieved_k = retrieved[:k]
    retrieved_set = set(retrieved_k)
    relevant_set = set(relevant)

    tp = len(retrieved_set & relevant_set)

    precision = tp / len(retrieved_k) if retrieved_k else 0
    recall = tp / len(relevant_set) if relevant_set else 0

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1, tp

# =========================
# Test Queries + Gold Labels
# ⚠️ Replace with real dataset
# =========================
test_queries = {
    "theft": "盗窃罪的量刑标准",
    "contract": "合同违约的赔偿责任",
    "traffic": "交通肇事罪的构成要件"
}

gold_labels = {
    "theft": ["中华人民共和国刑法_264"],
    "contract": ["民法典_577"],
    "traffic": ["中华人民共和国刑法_133"]
}

print("=" * 70)
print("Running Evaluation")
print("=" * 70)

macro_p = macro_r = macro_f1 = 0
total_tp = total_retrieved = total_relevant = 0

for qid, query in test_queries.items():

    print(f"\nQuery: {query}")

    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    query_vec = np.array([query_embedding], dtype=np.float32)

    scores, indices = index.search(query_vec, TOP_K)

    retrieved_ids = []

    for idx in indices[0]:
        mapping_info = mapping.get(str(idx))
        if mapping_info:
            law = mapping_info.get("law_name", "")
            article = mapping_info.get("article_id", "")
            doc_id = f"{law}_{article}"
            retrieved_ids.append(doc_id)

    relevant = gold_labels[qid]

    p, r, f1, tp = compute_f1_at_k(retrieved_ids, relevant, TOP_K)

    print(f"  Precision@{TOP_K}: {p:.4f}")
    print(f"  Recall@{TOP_K}:    {r:.4f}")
    print(f"  F1@{TOP_K}:        {f1:.4f}")

    macro_p += p
    macro_r += r
    macro_f1 += f1

    total_tp += tp
    total_retrieved += TOP_K
    total_relevant += len(relevant)

# Macro
num_q = len(test_queries)
macro_p /= num_q
macro_r /= num_q
macro_f1 /= num_q

# Micro
micro_p = total_tp / total_retrieved if total_retrieved else 0
micro_r = total_tp / total_relevant if total_relevant else 0
micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print("\nMacro Average:")
print(f"  Precision@{TOP_K}: {macro_p:.4f}")
print(f"  Recall@{TOP_K}:    {macro_r:.4f}")
print(f"  F1@{TOP_K}:        {macro_f1:.4f}")

print("\nMicro Average:")
print(f"  Precision@{TOP_K}: {micro_p:.4f}")
print(f"  Recall@{TOP_K}:    {micro_r:.4f}")
print(f"  F1@{TOP_K}:        {micro_f1:.4f}")

print("\nEvaluation Complete.")
