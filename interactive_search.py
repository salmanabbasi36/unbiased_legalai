#!/usr/bin/env python3
"""
Interactive Legal Retrieval System (Offline Mode)
Uses only local models - NO HuggingFace/GitHub access required.
"""
import sys
import os
import json
import numpy as np
from pathlib import Path

# ============================================================================
# OFFLINE MODE: Force all libraries to use local models only
# ============================================================================
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ============================================================================
# LOCAL MODEL CONFIGURATION
# ============================================================================
LOCAL_MODEL_PATH = "/home/share/models/modelscope/BAAI/bge-m3"

_faiss_gpu_res = None  # keep reference so GPU index stays valid

def load_system():
    """Load FAISS index and components (offline mode)."""
    print("🔧 Loading Legal Retrieval System (OFFLINE MODE)...")
    print("   ✓ No HuggingFace access")
    print("   ✓ No GitHub access")
    print("   ✓ Using local models only")
    print()
    
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Install using Tsinghua mirror:")
        print("   pip install -i https://pypi.tuna.tsinghua.edu.cn/simple faiss-cpu sentence-transformers")
        return None
    
    # Paths
    index_path = Path("data/processed/embeddings/law_chunk_index.faiss")
    mapping_path = Path("data/processed/embeddings/law_chunk_id_mapping.json")
    chunks_path = Path("data/processed/law_chunks.jsonl")
    
    # Check files
    if not index_path.exists() or not mapping_path.exists():
        print("❌ Index files not found. Run: python scripts/build_chunk_faiss_index.py")
        return None
    
    # Load FAISS index (GPU required unless ALLOW_CPU_FAISS=1)
    global _faiss_gpu_res
    index = faiss.read_index(str(index_path))
    try:
        if _faiss_gpu_res is None:
            _faiss_gpu_res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(_faiss_gpu_res, 0, index)
        print("   ✓ FAISS index on GPU")
    except Exception:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
        from gpu_utils import require_faiss_gpu_on_failure
        require_faiss_gpu_on_failure()
        print("   ✓ FAISS index on CPU (ALLOW_CPU_FAISS=1)")
    
    # Load ID mapping
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    
    # Load chunks
    chunks = {}
    if chunks_path.exists():
        with open(chunks_path, 'r', encoding='utf-8') as f:
            for line in f:
                chunk = json.loads(line)
                chunks[chunk['chunk_id']] = chunk
    
    # Load model from LOCAL path (NO internet access)
    print(f"📂 Loading model from: {LOCAL_MODEL_PATH}")
    if not Path(LOCAL_MODEL_PATH).exists():
        print(f"❌ Model not found at {LOCAL_MODEL_PATH}")
        print(f"   Available models: ls /home/share/models/modelscope/BAAI/")
        return None
    
    try:
        try:
            import torch
            _dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            _dev = "cpu"
        model = SentenceTransformer(LOCAL_MODEL_PATH, device=_dev)
        print(f"✅ Model loaded successfully on {_dev} (offline)")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None
    
    print(f"✅ System ready: {index.ntotal:,} law chunks indexed")
    print(f"✅ Offline mode: No internet required\n")
    
    return {
        'index': index,
        'mapping': mapping,
        'chunks': chunks,
        'model': model
    }

def search(query, system, top_k=5):
    """Search for relevant law articles."""
    # Encode query
    query_vec = system['model'].encode([query], normalize_embeddings=True)[0]
    query_vec = np.array([query_vec], dtype=np.float32)
    
    # Search FAISS
    scores, indices = system['index'].search(query_vec, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        chunk_id = system['mapping'].get(str(idx))
        if chunk_id:
            chunk_info = chunk_id if isinstance(chunk_id, dict) else {'chunk_id': chunk_id}
            actual_chunk_id = chunk_info.get('chunk_id', chunk_id)
            
            if actual_chunk_id in system['chunks']:
                chunk = system['chunks'][actual_chunk_id]
                results.append({
                    'score': float(score),
                    'law_name': chunk.get('law_name', 'N/A'),
                    'article_id': chunk.get('article_id', 'N/A'),
                    'text': chunk.get('text', ''),
                    'chunk_id': actual_chunk_id
                })
    
    return results

def display_results(query, results):
    """Display search results in a formatted way."""
    print("\n" + "="*80)
    print(f"📝 Query: {query}")
    print("="*80)
    
    if not results:
        print("❌ No results found")
        return
    
    for i, result in enumerate(results, 1):
        print(f"\n┌─ Result #{i} " + "─"*65)
        print(f"│ 📊 Relevance Score: {result['score']:.4f}")
        print(f"│ 📕 Law: {result['law_name']}")
        print(f"│ 📄 Article: {result['article_id']}")
        print(f"├─ Text " + "─"*70)
        
        # Display text (first 400 chars)
        text = result['text']
        if len(text) > 400:
            text = text[:400] + "..."
        for line in text.split('\n'):
            if line.strip():
                print(f"│ {line}")
        print("└" + "─"*78)

def interactive_mode(system):
    """Interactive mode - user inputs queries."""
    print("\n" + "="*80)
    print("🎯 INTERACTIVE LEGAL SEARCH MODE (OFFLINE)")
    print("="*80)
    print("\nHow to use:")
    print("  • Type your legal question or case description in Chinese or English")
    print("  • Press Enter to get relevant law articles")
    print("  • Type 'exit' or 'quit' to stop")
    print("  • Type 'examples' to see sample queries")
    print("\n🔒 Offline Mode: All processing done locally, no internet access")
    print("="*80)
    
    while True:
        try:
            query = input("\n💬 Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if query.lower() == 'examples':
                show_examples()
                continue
            
            # Search
            print("🔍 Searching (offline)...")
            results = search(query, system, top_k=5)
            display_results(query, results)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def show_examples():
    """Show example queries."""
    print("\n" + "="*80)
    print("📚 EXAMPLE QUERIES")
    print("="*80)
    print("\n🇨🇳 Chinese Examples:")
    print("  • 盗窃罪的量刑标准")
    print("  • 合同违约的赔偿责任")
    print("  • 交通肇事罪的构成要件")
    print("  • 故意伤害罪的定义")
    print("  • 离婚财产分割的规定")
    print("\n🇬🇧 English Examples:")
    print("  • What are the penalties for theft?")
    print("  • Contract breach compensation")
    print("  • Elements of traffic accident crimes")
    print("  • Definition of intentional injury")
    print("  • Property division in divorce")
    print("="*80)

def batch_mode(queries, system):
    """Batch mode - process multiple queries."""
    print("\n" + "="*80)
    print(f"📦 BATCH MODE: Processing {len(queries)} queries (offline)")
    print("="*80)
    
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}]")
        results = search(query, system, top_k=3)
        display_results(query, results)

def main():
    """Main function."""
    # Load system
    system = load_system()
    if not system:
        return 1
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        # Batch mode with queries from command line
        queries = sys.argv[1:]
        batch_mode(queries, system)
    else:
        # Interactive mode
        interactive_mode(system)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
