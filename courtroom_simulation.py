#!/usr/bin/env python3
"""
Courtroom Simulation (GPU-Accelerated, Offline Mode)
Uses local FAISS indexes + BGE-M3 model on GPU.

Indexes used:
  - indexes/faiss_statutes.index      (532 law articles with text)
  - indexes/faiss_precedents.index    (180K case precedents with text)
  - indexes/faiss_statutes_meta.jsonl
  - indexes/faiss_precedents_meta.jsonl

Scenarios:
  1. Judge Assistance     – Sentencing determination
  2. Lawyer's Research    – Building case arguments
  3. Multi-Aspect Analysis – Comprehensive case review
"""
import sys, os, json, time
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Offline mode ──────────────────────────────────────────────────────────────
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

LOCAL_MODEL_PATH = "/home/share/models/modelscope/BAAI/bge-m3"
BASE = Path(__file__).resolve().parent


# ══════════════════════════════════════════════════════════════════════════════
class LegalRetriever:
    """GPU-accelerated legal retriever using FAISS + BGE-M3."""

    def __init__(self):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        print(f"  ✓ Device : {self.device.upper()} ({gpu_name})")

        # Load embedding model on GPU
        t0 = time.time()
        self.model = SentenceTransformer(LOCAL_MODEL_PATH, device=self.device)
        print(f"  ✓ Model  : BGE-M3 loaded ({time.time()-t0:.1f}s)")

        # ── Load statutes index ──────────────────────────────────────────────
        stat_idx_path = BASE / "indexes" / "faiss_statutes.index"
        stat_meta_path = BASE / "indexes" / "faiss_statutes_meta.jsonl"
        self.stat_index = faiss.read_index(str(stat_idx_path))
        self.stat_meta = []
        with open(stat_meta_path, "r", encoding="utf-8") as f:
            for line in f:
                self.stat_meta.append(json.loads(line))
        print(f"  ✓ Statutes : {self.stat_index.ntotal} articles loaded")

        # Move statutes index to GPU
        if self.device == "cuda":
            res = faiss.StandardGpuResources()
            self.stat_index = faiss.index_cpu_to_gpu(res, 0, self.stat_index)
            print(f"  ✓ Statutes FAISS index moved to GPU")

        # ── Load precedents index ────────────────────────────────────────────
        prec_idx_path = BASE / "indexes" / "faiss_precedents.index"
        prec_meta_path = BASE / "indexes" / "faiss_precedents_meta.jsonl"
        if prec_idx_path.exists() and prec_meta_path.exists():
            self.prec_index = faiss.read_index(str(prec_idx_path))
            self.prec_meta = []
            with open(prec_meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    self.prec_meta.append(json.loads(line))
            print(f"  ✓ Precedents: {self.prec_index.ntotal} case chunks loaded")
            if self.device == "cuda":
                res2 = faiss.StandardGpuResources()
                self.prec_index = faiss.index_cpu_to_gpu(res2, 0, self.prec_index)
                print(f"  ✓ Precedents FAISS index moved to GPU")
        else:
            self.prec_index = None
            self.prec_meta = []
            print("  ⚠ Precedents index not found – statute-only mode")

    def _encode(self, query: str) -> np.ndarray:
        vec = self.model.encode([query], normalize_embeddings=True,
                                show_progress_bar=False)
        return np.array(vec, dtype=np.float32)

    def search_statutes(self, query: str, top_k: int = 5):
        qvec = self._encode(query)
        scores, indices = self.stat_index.search(qvec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.stat_meta):
                m = self.stat_meta[idx]
                results.append({
                    "score": float(score),
                    "law": m.get("law", "N/A"),
                    "article_id": m.get("article_id", "N/A"),
                    "text": m.get("text", ""),
                })
        return results

    def search_precedents(self, query: str, top_k: int = 3):
        if self.prec_index is None:
            return []
        qvec = self._encode(query)
        scores, indices = self.prec_index.search(qvec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.prec_meta):
                m = self.prec_meta[idx]
                results.append({
                    "score": float(score),
                    "case_id": m.get("case_id", "N/A"),
                    "section": m.get("section", "N/A"),
                    "text": m.get("text", ""),
                    "labels": m.get("labels", []),
                })
        return results


# ══════════════════════════════════════════════════════════════════════════════
def print_statute_results(results, header="📚 Retrieved Law Articles"):
    print(f"\n{header}:")
    for i, r in enumerate(results, 1):
        print(f"\n┌─ [{i}] {'─'*78}")
        print(f"│ 📕 Law     : {r['law']}")
        print(f"│ 📄 Article : {r['article_id']}")
        print(f"│ 📊 Score   : {r['score']:.4f}")
        print(f"├─ Text {'─'*76}")
        text = r["text"][:400] + ("..." if len(r["text"]) > 400 else "")
        for line in text.split("\n"):
            if line.strip():
                print(f"│  {line.strip()}")
        print(f"└{'─'*84}")


def print_precedent_results(results, header="📂 Similar Past Cases"):
    if not results:
        return
    print(f"\n{header}:")
    for i, r in enumerate(results, 1):
        print(f"\n┌─ [{i}] {'─'*78}")
        print(f"│ 🗂  Case    : {r['case_id']}")
        print(f"│ 📑 Section : {r['section']}")
        print(f"│ 📊 Score   : {r['score']:.4f}")
        if r.get("labels"):
            print(f"│ 🏷  Labels  : {', '.join(str(l) for l in r['labels'][:5])}")
        print(f"├─ Text {'─'*76}")
        text = r["text"][:300] + ("..." if len(r["text"]) > 300 else "")
        for line in text.split("\n"):
            if line.strip():
                print(f"│  {line.strip()}")
        print(f"└{'─'*84}")


# ── Scenario 1: Judge Assistance ─────────────────────────────────────────────
def scenario_1(retriever):
    print("\n" + "="*90)
    print("🏛️  SCENARIO 1: JUDGE ASSISTANCE DURING TRIAL")
    print("="*90)
    print("\n📋 Case:")
    print("   Defendant stole items worth 50,000 RMB from a warehouse.")
    print("   The judge needs sentencing standards and relevant precedents.")
    print("-"*90)

    query = "盗窃罪五万元以上的量刑标准"
    print(f"\n🔍 Judge's Query: \"{query}\"")
    print(f"   (Sentencing standards for theft over 50,000 RMB)")

    t0 = time.time()
    statutes = retriever.search_statutes(query, top_k=5)
    precedents = retriever.search_precedents(query, top_k=3)
    elapsed = time.time() - t0
    print(f"\n⚡ Retrieval completed in {elapsed:.3f}s (GPU-accelerated)")

    print_statute_results(statutes)
    print_precedent_results(precedents)

    print("\n✅ Judge can now determine sentencing based on retrieved provisions and precedents.")


# ── Scenario 2: Lawyer's Research ────────────────────────────────────────────
def scenario_2(retriever):
    print("\n" + "="*90)
    print("👔 SCENARIO 2: LAWYER'S CASE PREPARATION")
    print("="*90)
    print("\n📋 Case:")
    print("   Client claims breach of a supply contract.")
    print("   Lawyer needs provisions on liability, damages, and remedies.")
    print("-"*90)

    queries = [
        ("合同违约的法律责任", "Legal liability for contract breach"),
        ("违约金的计算方法和标准", "Calculating liquidated damages"),
        ("实际损失的赔偿范围", "Scope of compensation for actual losses"),
    ]

    all_statute_refs = []
    for qi, (q_cn, q_en) in enumerate(queries, 1):
        print(f"\n📌 Research Point {qi}: {q_en}")
        print(f"   Query: \"{q_cn}\"")

        t0 = time.time()
        statutes = retriever.search_statutes(q_cn, top_k=3)
        elapsed = time.time() - t0

        print(f"   ⚡ {len(statutes)} articles found in {elapsed:.3f}s")
        for j, r in enumerate(statutes, 1):
            print(f"   {j}. {r['law']} – {r['article_id']}  (score: {r['score']:.4f})")
            print(f"      {r['text'][:120]}...")
            all_statute_refs.append(r)

    # Also search precedents for the whole case
    print(f"\n📂 Searching for similar contract dispute precedents...")
    precedents = retriever.search_precedents("合同违约纠纷赔偿", top_k=3)
    print_precedent_results(precedents)

    print(f"\n✅ Lawyer compiled {len(all_statute_refs)} statutory references + {len(precedents)} precedents.")


# ── Scenario 3: Multi-Aspect Analysis ────────────────────────────────────────
def scenario_3(retriever):
    print("\n" + "="*90)
    print("🔬 SCENARIO 3: MULTI-ASPECT CASE ANALYSIS")
    print("="*90)
    print("\n📋 Case:")
    print("   Traffic accident causing injury (1 dead) and property damage.")
    print("   Prosecutor analyzes criminal liability, civil compensation, and insurance.")
    print("-"*90)

    aspects = {
        "🔴 Criminal Liability": "交通肇事罪的构成要件和量刑标准",
        "🟠 Civil Compensation": "交通事故人身损害赔偿标准和范围",
        "🔵 Insurance Claims":  "机动车交通事故责任强制保险理赔",
    }

    report = {}
    total_refs = 0

    for aspect_name, query in aspects.items():
        print(f"\n🎯 {aspect_name}")
        print(f"   Query: \"{query}\"")

        t0 = time.time()
        statutes = retriever.search_statutes(query, top_k=3)
        precedents = retriever.search_precedents(query, top_k=2)
        elapsed = time.time() - t0

        report[aspect_name] = {"statutes": statutes, "precedents": precedents}
        total_refs += len(statutes) + len(precedents)

        print(f"   ⚡ Retrieved in {elapsed:.3f}s")
        for j, r in enumerate(statutes, 1):
            print(f"   📕 {j}. {r['law']} – {r['article_id']}  ({r['score']:.4f})")
        for j, r in enumerate(precedents, 1):
            print(f"   📂 {j}. Case {r['case_id']} – {r['section']}  ({r['score']:.4f})")

    # Final report
    print("\n" + "="*90)
    print("📊 COMPREHENSIVE LEGAL ANALYSIS REPORT")
    print("="*90)
    print(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Refs: {total_refs}")
    print(f"GPU Mode  : {'Yes' if retriever.device == 'cuda' else 'No'}")

    for aspect, data in report.items():
        print(f"\n【{aspect}】")
        for i, r in enumerate(data["statutes"], 1):
            print(f"  Law {i}. {r['article_id']} ({r['law']}) – score {r['score']:.4f}")
            print(f"         {r['text'][:200]}...")
        for i, r in enumerate(data["precedents"], 1):
            print(f"  Case {i}. {r['case_id']} ({r['section']}) – score {r['score']:.4f}")

    print("\n✅ Complete legal framework established for prosecution.")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "="*90)
    print("🏛️  LEGAL RETRIEVAL SYSTEM – COURTROOM SIMULATION")
    print("="*90)
    print("\n🔒 Offline Mode | GPU-Accelerated | Local Models Only")
    print("-"*90)

    print("\n⏳ Loading retrieval system...")
    t_load = time.time()
    retriever = LegalRetriever()
    print(f"  ✓ System ready in {time.time()-t_load:.1f}s\n")

    print("="*90)
    print("Running all 3 scenarios automatically...")
    print("="*90)

    scenario_1(retriever)
    scenario_2(retriever)
    scenario_3(retriever)

    print("\n" + "="*90)
    print("🏛️  ALL SCENARIOS COMPLETED SUCCESSFULLY")
    print("="*90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
