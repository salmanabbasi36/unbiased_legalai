# Legal Retrieval System - How to Give Prompts

This guide explains how to interact with the legal retrieval system and use it for courtroom simulations.

---

## 📝 Overview

The legal retrieval system uses AI embeddings to find relevant Chinese law articles based on your questions. It supports:
- **Natural language queries** (Chinese or English)
- **Interactive prompting** (ask questions in real-time)
- **Batch processing** (multiple queries at once)
- **Courtroom simulations** (realistic legal scenarios)

---

## 🎯 Method 1: Interactive Search

**Best for:** Exploring legal questions one at a time

### Usage:
```bash
python interactive_search.py
```

### Features:
- Type questions in natural language
- Get top-5 relevant law articles instantly
- See relevance scores and full article text
- Browse results interactively

### Example Session:
```
💬 Your question: 盗窃罪的量刑标准

🔍 Searching...

📝 Query: 盗窃罪的量刑标准
================================================================================
┌─ Result #1 ────────────────────────────────────────────────
│ 📊 Relevance Score: 0.7134
│ 📕 Law: 中华人民共和国刑法
│ 📄 Article: 第二百六十四条
├─ Text ──────────────────────────────────────────────────────
│ 盗窃公私财物，数额较大的，或者多次盗窃、入户盗窃、携带凶器盗窃、
│ 扒窃的，处三年以下有期徒刑、拘役或者管制，并处或者单处罚金...
└────────────────────────────────────────────────────────────

💬 Your question: [type next question or 'exit']
```

### Commands:
- **Any text** - Search for relevant laws
- **examples** - Show sample queries
- **exit/quit** - Exit the program

---

## 🚀 Method 2: Batch Mode (Command Line)

**Best for:** Processing multiple queries at once

### Usage:
```bash
python interactive_search.py "盗窃罪的量刑标准" "合同违约的赔偿责任" "交通肇事罪"
```

### Output:
Processes all queries and displays results for each one sequentially.

---

## 🏛️ Method 3: Courtroom Simulation

**Best for:** Understanding real-world legal AI applications

### Usage:
```bash
python courtroom_simulation.py
```

### Available Scenarios:

#### Scenario 1: Judge Assistance
- **Context:** Sentencing determination during trial
- **Query:** "盗窃罪五万元以上的量刑标准"
- **Output:** Relevant criminal law provisions with exact penalties

#### Scenario 2: Lawyer's Case Preparation
- **Context:** Building arguments for contract dispute
- **Queries:** Multiple research points (breach liability, damages, remedies)
- **Output:** Comprehensive legal references organized by topic

#### Scenario 3: Multi-Aspect Analysis
- **Context:** Traffic accident case analysis
- **Aspects:** Criminal liability, civil compensation, insurance
- **Output:** Full legal analysis report with all relevant laws

#### Scenario 4: Interactive Courtroom
- **Context:** Real-time retrieval during trial
- **Features:** 
  - Ask questions as trial proceeds
  - Navigate through trial phases
  - Get instant legal references

### Example:
```
Select a scenario:
  1 - Judge Assistance
  2 - Lawyer's Research
  3 - Multi-Aspect Analysis
  4 - Interactive Courtroom
  5 - Run All Scenarios

Enter choice: 1

🏛️  SCENARIO 1: JUDGE ASSISTANCE DURING TRIAL
================================================================================
📋 Case Context:
   A theft case is being tried. Defendant stole items worth 50,000 RMB.
   
⚖️  Judge's Action: Queries legal database for sentencing standards

🔍 Query: "盗窃罪五万元以上的量刑标准"

📚 Retrieved Legal References:
[Shows top 3 most relevant articles with full text]
```

---

## 💡 How to Write Effective Prompts

### ✅ Good Prompts (Specific):
```
盗窃罪的量刑标准                    # Theft sentencing standards
合同违约的赔偿责任                  # Contract breach liability
交通肇事罪致人死亡的刑罚            # Traffic accident causing death penalties
故意伤害罪轻伤的量刑                # Intentional injury (minor) sentencing
离婚时财产分割的法律规定            # Property division in divorce laws
```

### ❌ Too General (Less Effective):
```
盗窃                                # Theft (too broad)
合同                                # Contract (too broad)
```

### 🎯 Pro Tips:
1. **Be specific** - Include crime type, context, or specific legal aspect
2. **Use legal terms** - "量刑" (sentencing), "构成要件" (elements), "赔偿" (compensation)
3. **Add context** - "五万元以上" (over 50,000 RMB), "致人死亡" (causing death)
4. **Chinese works best** - System trained on Chinese legal corpus
5. **Complete sentences** - "交通肇事罪的构成要件是什么" works better than "交通肇事罪"

---

## 📊 Understanding Results

### Relevance Score:
- **0.70 - 1.00** - Highly relevant, exact match
- **0.50 - 0.70** - Moderately relevant, related topic
- **0.00 - 0.50** - Loosely related

### Result Fields:
```
┌─ Result #1 ────────────────────────────────────────────────
│ 📊 Relevance Score: 0.7134        # How well it matches query
│ 📕 Law: 中华人民共和国刑法          # Law name
│ 📄 Article: 第二百六十四条          # Article number
├─ Text ────────────────────────────────────────────────────
│ [Full article text appears here]
└────────────────────────────────────────────────────────────
```

---

## 🔧 System Architecture

### How It Works:
1. **Your prompt** → Converted to 1024-dim embedding vector
2. **FAISS search** → Finds similar embeddings in 32,780 law chunk database
3. **Ranking** → Returns top-K most similar articles by cosine similarity
4. **Display** → Shows results with metadata and full text

### Technical Details:
- **Model:** BAAI/bge-m3 (multilingual, Chinese-optimized)
- **Index:** FAISS IndexFlatIP (exact search, no approximation)
- **Database:** 1,013 Chinese laws, chunked into 32,780 segments
- **Speed:** ~93ms per query (dense retrieval)

---

## 📚 Example Queries by Legal Domain

### Criminal Law (刑法):
```
盗窃罪的量刑标准
故意伤害罪的构成要件
交通肇事罪致人死亡
诈骗罪数额巨大的量刑
抢劫罪的加重情节
```

### Civil Law (民法):
```
合同违约的赔偿责任
离婚财产分割规定
继承权的法定顺序
侵权责任的构成要件
物权的取得方式
```

### Procedure Law (诉讼法):
```
刑事案件的上诉期限
民事诉讼的管辖规定
证据的合法性要求
执行程序的启动条件
```

---

## 🎓 Courtroom Use Cases

### For Judges:
- Quick reference during trial
- Verify sentencing ranges
- Check procedural requirements
- Resolve legal questions on the spot

### For Lawyers:
- Case preparation and research
- Finding supporting statutes
- Identifying relevant precedents
- Building legal arguments

### For Prosecutors:
- Multi-aspect case analysis
- Determining charges
- Calculating penalties
- Preparing legal opinions

### For Researchers:
- Exploring legal frameworks
- Comparing different laws
- Analyzing legal coverage
- Academic research

---

## 📖 Quick Start Examples

### Example 1: Simple Query
```bash
python interactive_search.py
# Type: 盗窃罪的量刑标准
# Get: Relevant criminal law articles on theft sentencing
```

### Example 2: Multiple Queries
```bash
python interactive_search.py "盗窃罪" "抢劫罪" "诈骗罪"
# Batch process 3 crime types
```

### Example 3: Courtroom Demo
```bash
python courtroom_simulation.py
# Choose: 4 (Interactive Courtroom)
# Try: Type legal questions as if you're in court
```

---

## 🔍 Testing System Health

Before using, verify system is working:

```bash
# Quick 5-second check
python quick_check.py

# Full system verification
python verify_system.py

# Test with sample queries
python test_retrieval.py
```

---

## 📈 Performance Metrics

Based on evaluation with 34,462 CAIL test cases:

| Metric          | Value  | Meaning                              |
|-----------------|--------|--------------------------------------|
| Recall@10       | 2.10%  | 2.10% of relevant articles retrieved |
| Precision@10    | 4.17%  | 4.17% of retrieved are relevant      |
| Latency         | 93ms   | Average query time                   |
| Index Size      | 32,780 | Law chunks indexed                   |

---

## 💻 System Requirements

- **Python:** 3.8+
- **Packages:** faiss-cpu, sentence-transformers, numpy
- **Storage:** ~500MB for index and embeddings
- **RAM:** ~2GB minimum
- **GPU:** Optional (CPU works fine)

---

## 📁 File Locations

```
interactive_search.py          # Interactive prompt interface
courtroom_simulation.py        # Courtroom scenarios
test_retrieval.py              # Test with sample queries
data/processed/embeddings/     # FAISS index and mappings
data/processed/law_chunks.jsonl # Law article chunks
```

---

## 🆘 Troubleshooting

### "Index files not found"
```bash
# Build the FAISS index first:
python scripts/build_chunk_faiss_index.py
```

### "Missing dependency"
```bash
pip install faiss-cpu sentence-transformers
```

### "No results found"
- Try more specific queries
- Use Chinese legal terminology
- Check if query is too short

### "Model download slow"
- First run downloads BAAI/bge-m3 (~2GB)
- Be patient, subsequent runs are fast

---

## 🎯 Next Steps

1. **Start with:** `python interactive_search.py`
2. **Try examples** to understand system behavior
3. **Explore courtroom scenarios** for real-world applications
4. **Customize** for your specific legal domain

---

## 📝 Citation

If using for research:

```
Legal Retrieval System using BAAI/bge-m3 embeddings and FAISS
Dataset: CAIL (Chinese AI and Law), 34,462 test cases
Index: 32,780 law chunks from 1,013 Chinese laws
Performance: Recall@10=2.10%, Latency=93ms
```

---

**🚀 Ready to start? Run `python interactive_search.py` and type your first legal question!**
