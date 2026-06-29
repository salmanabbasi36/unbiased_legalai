# Offline Setup Guide - No HuggingFace/GitHub Access

This guide shows how to use the legal retrieval system **completely offline** using only local models and Tsinghua mirrors.

---

## 🔒 System Configuration

### ✅ What Works Offline
- ✓ All retrieval and search operations
- ✓ FAISS vector similarity search
- ✓ Embedding model (BAAI/bge-m3) from local cache
- ✓ BM25 ranking
- ✓ Interactive search interface
- ✓ Courtroom simulations

### ❌ What Requires Internet (One-time Setup Only)
- Python package installation (using Tsinghua mirror)
- First-time model download (if not cached)

---

## 📦 Step 1: Configure pip for Tsinghua Mirror

### Check Current Configuration

```bash
pip config list
```

**Expected output:**
```
global.index-url='https://pypi.tuna.tsinghua.edu.cn/simple'
global.trusted-host='pypi.tuna.tsinghua.edu.cn'
```

✅ **Your system is ALREADY configured!** The pip config shows Tsinghua mirror is active.

### If Not Configured (Manual Setup)

```bash
# Set Tsinghua mirror as default
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

# Verify
pip config list
```

### Alternative: Use Mirror Per Command

```bash
# Install packages using Tsinghua mirror
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple package-name
```

---

## 🤖 Step 2: Verify Local Models

### Check Available Models

```bash
# List all models in shared folder
ls -lh /home/share/models/modelscope/BAAI/

# Expected output:
# bge-m3/              (2.2 GB) - Main embedding model
# bge-reranker-base/   (500 MB) - Reranking model
```

### Your Local Model Paths

```
Primary Embedding Model:
  Path: /home/share/models/modelscope/BAAI/bge-m3
  Size: 2.2 GB
  Type: sentence-transformers compatible
  
Reranking Models:
  Path: /home/share/models/modelscope/bge/bge-reranker-base
  Size: ~500 MB
  Type: cross-encoder
```

### Verify Models Exist

```bash
# Check main model
ls -lh /home/share/models/modelscope/BAAI/bge-m3/
# Should show: config.json, modules.json, pytorch_model.bin, etc.

# Check reranker
ls -lh /home/share/models/modelscope/bge/bge-reranker-base/
```

---

## 🔧 Step 3: Install Python Packages (Using Tsinghua Mirror)

### Install Required Packages

```bash
# Using Tsinghua mirror (already configured in your system)
pip install -r requirements-embeddings.txt

# Or install individually:
pip install sentence-transformers faiss-cpu numpy torch rank_bm25 jieba FlagEmbedding
```

### Packages Will Download From:
- **Source:** https://pypi.tuna.tsinghua.edu.cn/simple
- **NOT from:** pypi.org (blocked or slow)
- **Cache location:** ~/.cache/pip/

---

## 🚫 Step 4: Enforce Offline Mode

### Environment Variables (Already Set in Scripts)

All updated scripts automatically set:

```python
os.environ["HF_HUB_OFFLINE"] = "1"          # No HuggingFace Hub access
os.environ["TRANSFORMERS_OFFLINE"] = "1"    # No model downloads
os.environ["HF_DATASETS_OFFLINE"] = "1"     # No dataset downloads
```

### Scripts with Offline Mode:

✅ `interactive_search.py` - Updated  
✅ `courtroom_simulation.py` - Updated  
✅ `scripts/embed_chunks_multi_gpu.py` - Already has it  
✅ `scripts/build_chunk_faiss_index.py` - Already has it  
✅ `scripts/eval_*.py` - Already have it  

### Manual Offline Mode (If Needed)

```bash
# Set environment variables before running
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Then run your script
python interactive_search.py
```

---

## 🎯 Step 5: Verify Offline Setup

### Quick Test

```bash
# Test 1: Check pip mirror
pip config list | grep tsinghua
# Should show: pypi.tuna.tsinghua.edu.cn

# Test 2: Check local model exists
ls /home/share/models/modelscope/BAAI/bge-m3/config.json
# Should show: config.json exists

# Test 3: Check FAISS index exists
ls data/processed/embeddings/law_chunk_index.faiss
# Should show: index file exists

# Test 4: Run system health check
python quick_check.py
# Should show: ✅ All systems healthy
```

### Full Offline Test

```bash
# Disconnect from internet (if possible) or block HuggingFace
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Run interactive search
python interactive_search.py
# Should work WITHOUT internet access
```

---

## 📚 Usage Examples (Offline)

### Example 1: Interactive Search

```bash
python interactive_search.py
```

**Output:**
```
🔧 Loading Legal Retrieval System (OFFLINE MODE)...
   ✓ No HuggingFace access
   ✓ No GitHub access
   ✓ Using local models only

📂 Loading model from: /home/share/models/modelscope/BAAI/bge-m3
✅ Model loaded successfully (offline)
✅ System ready: 32,780 law chunks indexed
✅ Offline mode: No internet required

💬 Your question: 盗窃罪的量刑标准
🔍 Searching (offline)...
[Results shown...]
```

### Example 2: Courtroom Simulation

```bash
python courtroom_simulation.py
```

**Output:**
```
🏛️  LEGAL RETRIEVAL SYSTEM - COURTROOM SIMULATION (OFFLINE MODE)

🔒 Offline Status:
   ✓ No HuggingFace access
   ✓ No GitHub access
   ✓ All models from /home/share/models/
   ✓ 100% local processing

Select a scenario: [1-5]
```

### Example 3: Batch Queries

```bash
python interactive_search.py "盗窃罪" "合同违约" "交通肇事罪"
```

All processing done offline, no internet required.

---

## 🔍 Available Mirror Options

### Tsinghua Mirror (Currently Configured ✅)

```bash
# pip packages
https://pypi.tuna.tsinghua.edu.cn/simple

# Configuration
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### Alternative Chinese Mirrors (If Needed)

```bash
# Alibaba mirror
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

# Huawei mirror
pip config set global.index-url https://repo.huaweicloud.com/repository/pypi/simple

# USTC mirror
pip config set global.index-url https://mirrors.ustc.edu.cn/pypi/web/simple
```

---

## 🛠️ Troubleshooting

### Problem 1: "Cannot connect to HuggingFace"

**Solution:** System already configured for offline mode. If error persists:

```bash
# Force offline mode
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Run script
python interactive_search.py
```

### Problem 2: "Model not found at /home/share/..."

**Check model path:**
```bash
ls -lh /home/share/models/modelscope/BAAI/bge-m3/
```

**If missing:**
```
Model should already be there. Contact system administrator.
Location: node237:/home/share/models/
```

### Problem 3: "pip install fails"

**Solution:** Use Tsinghua mirror explicitly:

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple package-name
```

### Problem 4: "Offline mode but trying to download"

**Check environment variables:**
```bash
echo $HF_HUB_OFFLINE    # Should be: 1
echo $TRANSFORMERS_OFFLINE    # Should be: 1
```

**Set if not present:**
```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

---

## 📊 System Architecture (Offline)

```
┌─────────────────────────────────────────────────────────────┐
│                    USER QUERY                               │
│              (Chinese or English)                           │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│           EMBEDDING MODEL (OFFLINE)                         │
│  Path: /home/share/models/modelscope/BAAI/bge-m3          │
│  Mode: sentence_transformers.SentenceTransformer()         │
│  Config: HF_HUB_OFFLINE=1 (no internet)                   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼ (1024-dim vector)
┌─────────────────────────────────────────────────────────────┐
│               FAISS INDEX (LOCAL)                           │
│  Path: data/processed/embeddings/law_chunk_index.faiss     │
│  Type: IndexFlatIP (inner product)                         │
│  Size: 32,780 vectors                                      │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              TOP-K RESULTS                                  │
│  Ranked by cosine similarity                               │
│  Metadata from: law_chunk_id_mapping.json                  │
└─────────────────────────────────────────────────────────────┘

NO INTERNET ACCESS AT ANY STAGE
```

---

## ✅ Verification Checklist

Before running the system, verify:

- [x] pip configured for Tsinghua mirror: `pip config list`
- [x] Local model exists: `ls /home/share/models/modelscope/BAAI/bge-m3/`
- [x] FAISS index exists: `ls data/processed/embeddings/law_chunk_index.faiss`
- [x] Offline scripts updated: `interactive_search.py`, `courtroom_simulation.py`
- [x] Environment variables set: `HF_HUB_OFFLINE=1`
- [x] Packages installed: `pip list | grep -E "faiss|sentence-transformers"`

---

## 🎯 Quick Start Commands

```bash
# 1. Verify setup
python quick_check.py

# 2. Test retrieval (offline)
python test_retrieval.py

# 3. Interactive search (offline)
python interactive_search.py

# 4. Courtroom simulation (offline)
python courtroom_simulation.py
```

All commands work **100% offline** after initial setup.

---

## 📁 Key Files Updated

```
✅ interactive_search.py        - Now uses /home/share/models/, offline mode
✅ courtroom_simulation.py      - Now uses /home/share/models/, offline mode
✅ OFFLINE_SETUP_GUIDE.md       - This guide
```

**Backup files (old versions):**
```
interactive_search.py.bak
courtroom_simulation.py.bak
```

---

## 🔗 Mirror Resources

### Tsinghua Open Source Mirrors
- **Website:** https://mirrors.tuna.tsinghua.edu.cn/
- **PyPI:** https://mirrors.tuna.tsinghua.edu.cn/help/pypi/
- **Status:** https://mirrors.tuna.tsinghua.edu.cn/status/

### Other Chinese Academic Mirrors
- **USTC:** https://mirrors.ustc.edu.cn/
- **Alibaba:** https://developer.aliyun.com/mirror/
- **Huawei:** https://mirrors.huaweicloud.com/

---

## 📝 Summary

**Current Status:**
- ✅ pip: Using Tsinghua mirror (configured)
- ✅ Models: Local at /home/share/models/ (2.2 GB cached)
- ✅ Scripts: Updated with offline mode enforced
- ✅ System: 100% offline capable

**No Access Required To:**
- ❌ HuggingFace Hub (models.huggingface.co)
- ❌ GitHub (github.com)
- ❌ PyPI.org (pypi.org) - using Tsinghua mirror instead

**Internet Required For:**
- One-time: pip package installation (from Tsinghua mirror)
- One-time: Model download (already done, cached in /home/share/)

**Runtime:**
- ✅ 100% offline
- ✅ No external API calls
- ✅ All data local

---

**Ready to use! Run `python interactive_search.py` to start.**

