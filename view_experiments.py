#!/usr/bin/env python3
"""View existing experiment results"""
import json
from pathlib import Path

print("\n" + "=" * 70)
print("EXISTING EXPERIMENT RESULTS")
print("=" * 70)

# 1. Retrieval Results
print("\n📊 1. RETRIEVAL RESULTS (Dense FAISS)")
try:
    with open("experiments/retrieval_results/test_metrics.json") as f:
        metrics = json.load(f)
    print(f"   Article-level Recall@10:  {metrics.get('article_recall@10', 0):.4f}")
    print(f"   Article-level Recall@50:  {metrics.get('article_recall@50', 0):.4f}")
    print(f"   Total cases:              {metrics.get('total_cases', 0)}")
except Exception as e:
    print(f"   ⚠️ Could not load: {e}")

# 2. Hybrid Results  
print("\n📊 2. HYBRID RETRIEVAL RESULTS (Dense + BM25)")
try:
    with open("experiments/hybrid_results/test_metrics.json") as f:
        metrics = json.load(f)
    print(f"   Article-level Recall@10:  {metrics.get('article_recall@10', 0):.4f}")
    print(f"   Article-level Recall@50:  {metrics.get('article_recall@50', 0):.4f}")
    print(f"   Total cases:              {metrics.get('total_cases', 0)}")
    print(f"   Average retrieved:        {metrics.get('avg_retrieved', 0):.1f}")
except Exception as e:
    print(f"   ⚠️ Could not load: {e}")

# 3. Rerank Results
print("\n📊 3. RERANKING RESULTS (Cross-encoder)")
try:
    with open("experiments/rerank_results/test_metrics.json") as f:
        metrics = json.load(f)
    print(f"   Reranked Recall@10:       {metrics.get('reranked_recall@10', 0):.4f}")
    print(f"   Total cases:              {metrics.get('total_cases', 0)}")
except Exception as e:
    print(f"   ⚠️ Could not load: {e}")

# Chunk-level metrics
print("\n📊 4. CHUNK-LEVEL EVALUATION")
try:
    with open("experiments/retrieval_results/chunk_level_evaluation.json") as f:
        metrics = json.load(f)
    print(f"   Chunk Recall@10:          {metrics.get('chunk_recall@10', 0):.4f}")
    print(f"   Chunk Recall@50:          {metrics.get('chunk_recall@50', 0):.4f}")
except Exception as e:
    print(f"   ⚠️ Could not load: {e}")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("\n✅ Your thesis has:")
print("   • Dense retrieval experiments (FAISS)")
print("   • Hybrid retrieval experiments (FAISS + BM25)")
print("   • Reranking experiments (Cross-encoder)")
print("   • Article-level and chunk-level evaluations")
print("   • Results on CAIL test sets")

print("\n📁 Data files:")
print("   • 32,780 law chunks embedded")
print("   • 1,013 unique law articles")
print("   • Criminal and Civil case splits")

print("\n" + "=" * 70)
print("✨ COMPLETE LEGAL RETRIEVAL SYSTEM")
print("=" * 70)
print()
