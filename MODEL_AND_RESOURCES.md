# Models and Online Resources Used

## 📊 Overview

This legal retrieval system uses AI models for embeddings and reranking. All models are **stored locally** and the system runs in **OFFLINE MODE** to avoid downloading from the internet during execution.

---

## 🤖 Models Used

### 1. **BAAI/bge-m3** (Primary Embedding Model)

**Purpose:** Converting legal text to 1024-dimensional vector embeddings

**Details:**
- **Model Type:** Multilingual embedding model (Chinese-optimized)
- **Dimensions:** 1024
- **Provider:** Beijing Academy of Artificial Intelligence (BAAI)
- **Original Source:** HuggingFace Model Hub
- **Local Path:** `/home/share/models/modelscope/BAAI/bge-m3`
- **Size:** ~2.2 GB
- **Usage:** Dense vector retrieval, query encoding

**Where it's used:**
- `scripts/embed_chunks_multi_gpu.py` - Creating embeddings for law chunks
- `scripts/build_chunk_faiss_index.py` - Building FAISS index
- `scripts/eval_retrieval*.py` - Evaluation scripts
- `interactive_search.py` - Interactive search interface
- `courtroom_simulation.py` - Courtroom simulations
- `test_retrieval.py` - Testing retrieval

**Online Access:**
- ✅ Pre-downloaded and stored locally
- ❌ No internet access during runtime (offline mode enabled)
- 🔗 Original: https://huggingface.co/BAAI/bge-m3

---

### 2. **BGE Reranker Base** (Reranking Model)

**Purpose:** Reranking retrieved results for better accuracy

**Details:**
- **Model Type:** Cross-encoder reranking model
- **Provider:** BAAI (Beijing Academy of Artificial Intelligence)
- **Local Path:** `/home/share/models/modelscope/bge/bge-reranker-base`
- **Usage:** Reranking top-K retrieved chunks before final output

**Where it's used:**
- `scripts/eval_rerank.py` - Line 45: DEFAULT_RERANKER_PATH

**Online Access:**
- ✅ Pre-downloaded and stored locally
- ❌ No internet access during runtime (offline mode)
- 🔗 Alternative: `cross-encoder/ms-marco-MiniLM-L-6-v2` (HuggingFace)

---

## 🌐 Internet Access & Offline Mode

### Offline Mode Configuration

**All scripts set these environment variables:**

```python
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
```

**Scripts with offline mode:**
- `scripts/build_faiss_index.py` (Line 24-25)
- `scripts/embed_chunks_multi_gpu.py` (Line 19-22)
- `scripts/eval_rerank.py` (Line 20-21)
- `scripts/eval_retrieval_chunks.py` (Line 20-21)
- `scripts/eval_retrieval_hybrid.py` (Line 33-34)
- `scripts/eval_retrieval.py` (Line 24-25)

**What this means:**
- ✅ System does NOT download models from HuggingFace during execution
- ✅ Models must be pre-downloaded and available locally
- ✅ No internet connection required to run the system
- ✅ All dependencies cached locally

---

## 📦 Dependencies & Package Sources

### Core Dependencies (from requirements-embeddings.txt)

```
sentence-transformers>=2.2.0    # HuggingFace Sentence Transformers library
faiss-cpu>=1.7.0                # Facebook AI Similarity Search
numpy>=1.24.0                   # Numerical computing
torch>=2.0.0                    # PyTorch deep learning framework
rank_bm25                       # BM25 ranking algorithm
jieba                           # Chinese text segmentation
FlagEmbedding                   # BGE model support
```

**Where packages are installed from:**
- 📦 **PyPI** (Python Package Index) - Standard pip install
- 🔗 Source: https://pypi.org/

**Installation command:**
```bash
pip install -r requirements-embeddings.txt
```

**One-time download:** Yes, packages download during `pip install`  
**Runtime download:** No, all packages cached in Python environment

---

## 🏗️ Architecture Summary

### Data Flow:

```
1. Legal Text Input
   ↓
2. Text → BAAI/bge-m3 → 1024-dim Vector Embedding
   ↓
3. FAISS IndexFlatIP → Similarity Search (32,780 vectors)
   ↓
4. Top-K Results Retrieved
   ↓
5. (Optional) BGE Reranker → Reranked Results
   ↓
6. Final Output: Relevant Law Articles
```

### Model Locations:

| Component | Model | Location | Size | Internet? |
|-----------|-------|----------|------|-----------|
| Embeddings | BAAI/bge-m3 | `/home/share/models/modelscope/BAAI/bge-m3` | 2.2 GB | ❌ Offline |
| Reranking | BGE Reranker | `/home/share/models/modelscope/bge/bge-reranker-base` | ~500 MB | ❌ Offline |
| FAISS Index | Custom | `data/processed/embeddings/law_chunk_index.faiss` | Local | ❌ No download |
| BM25 Index | Custom | `data/processed/bm25/` | Local | ❌ No download |

---

## 🔍 Detailed Model Information

### BAAI/bge-m3 Specifications

```json
{
  "model_name": "BAAI/bge-m3",
  "model_type": "sentence-transformers",
  "embedding_dimension": 1024,
  "max_sequence_length": 8192,
  "languages": ["zh", "en", "multilingual"],
  "optimization": "Chinese legal text",
  "normalization": true,
  "pooling": "mean pooling"
}
```

**Config loaded from:**
```
data/processed/embeddings/law_chunk_index_config.json
```

**Actual config content:**
```json
{
  "index_type": "IndexFlatIP",
  "normalized": true,
  "num_vectors": 32780,
  "embedding_dim": 1024,
  "model_path": "/home/share/models/modelscope/BAAI/bge-m3",
  "gpu_count": 1,
  "random_seed": 42,
  "created_at": "2026-02-16T19:43:12.133051+00:00"
}
```

---

## 🌍 External Resources Overview

### What Connects to Internet?

| Component | Internet Access | When? | Why? |
|-----------|----------------|-------|------|
| **Initial Setup** | ✅ Yes | First time only | Download models via HuggingFace |
| **pip install** | ✅ Yes | Package installation | Download Python packages from PyPI |
| **Runtime Execution** | ❌ No | All script runs | Offline mode enforced |
| **Model Loading** | ❌ No | During inference | Load from local cache |
| **FAISS Search** | ❌ No | Query time | Local vector search |
| **Data Processing** | ❌ No | Always | Local file operations |

### First-Time Setup (One-time Internet Access)

**Step 1: Install Python packages**
```bash
pip install -r requirements-embeddings.txt
# Downloads: sentence-transformers, faiss-cpu, torch, etc. from PyPI
```

**Step 2: Download models (if not pre-cached)**
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-m3')
# First run: Downloads ~2GB from HuggingFace
# Subsequent runs: Loads from ~/.cache/huggingface/
```

**Step 3: Copy to shared location (already done)**
```bash
# Models copied to: /home/share/models/modelscope/
# Accessible to all scripts without re-downloading
```

---

## 💡 Why Offline Mode?

### Benefits:

1. **Speed** - No network latency
2. **Reliability** - No dependency on internet connection
3. **Security** - No external API calls
4. **Reproducibility** - Same model version guaranteed
5. **Cost** - No API fees
6. **Privacy** - Legal data stays local

### Implementation:

All scripts check for local model first:
```python
# Example from embed_chunks_multi_gpu.py
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Force offline
model = SentenceTransformer("/home/share/models/modelscope/BAAI/bge-m3")
# Uses local path, never downloads
```

---

## 🔧 Troubleshooting

### "Model not found" Error

**Problem:** Script can't find model at local path

**Solution:**
```bash
# Option 1: Use HuggingFace to download (requires internet)
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# Option 2: Check if local path exists
ls -lh /home/share/models/modelscope/BAAI/bge-m3/

# Option 3: Update model_path in config
# Edit: data/processed/embeddings/law_chunk_index_config.json
```

### "Offline mode but model not cached"

**Problem:** HF_HUB_OFFLINE=1 but model not available locally

**Error:**
```
OSError: Cannot find model 'BAAI/bge-m3' in offline mode
```

**Solution:**
```bash
# Temporarily disable offline mode
export HF_HUB_OFFLINE=0

# Download model
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')"

# Re-enable offline mode
export HF_HUB_OFFLINE=1
```

---

## 📚 Additional Resources

### Model Documentation:

- **BAAI/bge-m3**: https://huggingface.co/BAAI/bge-m3
- **BGE Reranker**: https://huggingface.co/BAAI/bge-reranker-base
- **Sentence Transformers**: https://www.sbert.net/
- **FAISS**: https://github.com/facebookresearch/faiss

### Package Documentation:

- **sentence-transformers**: https://pypi.org/project/sentence-transformers/
- **faiss-cpu**: https://pypi.org/project/faiss-cpu/
- **torch**: https://pytorch.org/

---

## 🎯 Summary

**Models Used:**
1. BAAI/bge-m3 (embedding, 1024-dim, 2.2GB)
2. BGE Reranker Base (reranking, ~500MB)

**Online Resources:**
- **Source:** HuggingFace Model Hub + PyPI
- **When accessed:** Initial setup only
- **Runtime:** 100% offline, no internet required

**Local Storage:**
- Models: `/home/share/models/modelscope/`
- Index: `data/processed/embeddings/`
- All pre-cached and ready to use

**Internet Dependencies:**
- ❌ No API calls during runtime
- ❌ No model downloads during execution
- ✅ Fully self-contained system
- ✅ Works without internet connection

