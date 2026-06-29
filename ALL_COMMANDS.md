# Complete Command Reference - Results & Visualizations

## Quick Commands ⚡

```bash
# Show complete results with tables and graphs info
python show_results_complete.py

# Generate visualizations (creates PNG files)
python visualize_results.py

# System health check
python quick_check.py

# Test live retrieval
python test_retrieval.py
```

## Results Display 📊

### Tables Only
```bash
python show_results_complete.py
```
**Output:**
- Performance comparison table (Dense vs Hybrid)
- Key findings and analysis
- Graph file information
- File locations

### Generate Visualizations
```bash
python visualize_results.py
```
**Creates:**
- `experiments/visualizations/performance_overview.png` (420 KB)
  - 4-panel graph with Precision@K, Recall@K, F1@K, and comparison
- `experiments/visualizations/dense_vs_hybrid_k10.png` (137 KB)
  - Bar chart comparing Dense vs Hybrid at K=10

## View Generated Graphs 🖼️

```bash
# List visualization files
ls -lh experiments/visualizations/

# View on Linux
display experiments/visualizations/performance_overview.png
eog experiments/visualizations/performance_overview.png

# Copy to local machine
scp user@server:~/thesis/experiments/visualizations/*.png .
```

## Performance Results Summary 📈

### Dense Retrieval (FAISS)
| K  | Precision | Recall | F1     | Speed    |
|----|-----------|--------|--------|----------|
| 1  | 0.0543    | 0.0028 | 0.0052 | 92.6 ms  |
| 5  | 0.0462    | 0.0118 | 0.0177 |          |
| 10 | 0.0417    | 0.0210 | 0.0259 |          |
| 20 | 0.0365    | 0.0362 | 0.0335 |          |

### Hybrid Retrieval (Dense + BM25)
| K  | Precision | Recall | F1     | Speed      |
|----|-----------|--------|--------|------------|
| 5  | 0.0420    | 0.0079 | 0.0128 | 7762.2 ms  |
| 10 | 0.0420    | 0.0169 | 0.0226 |            |
| 15 | 0.0440    | 0.0264 | 0.0309 |            |
| 20 | 0.0390    | 0.0337 | 0.0331 |            |

### Key Findings
- **Dataset**: 34,462 test cases
- **Best Method**: Dense (FAISS)
  - Better recall: 2.10% vs 1.69% at K=10
  - Much faster: 83.8x faster (92ms vs 7762ms)
- **Speed-Accuracy**: Dense provides best balance

## All Available Scripts 📝

| Script | Purpose | Output |
|--------|---------|--------|
| `show_results_complete.py` | Complete results with tables | Terminal display |
| `visualize_results.py` | Generate graphs | PNG files |
| `quick_check.py` | System health check | Status report |
| `test_retrieval.py` | Live retrieval test | Query results |
| `final_summary.py` | Full system status | Detailed report |
| `view_experiments.py` | View all metrics | Metrics summary |

## Files Created 📁

```
experiments/visualizations/
├── performance_overview.png      # 4-panel metrics visualization
└── dense_vs_hybrid_k10.png       # Comparison bar chart

Top-level scripts:
├── show_results_complete.py      # Results display with tables
├── visualize_results.py          # Graph generation
├── quick_check.py                # Health check
├── test_retrieval.py             # Live retrieval test
├── final_summary.py              # System summary
├── view_experiments.py           # Metrics viewer
└── ALL_COMMANDS.md              # This file
```

## For Your Thesis 📚

### Include These Visualizations:
1. **performance_overview.png** - Shows all metrics across K values
2. **dense_vs_hybrid_k10.png** - Method comparison

### Cite These Metrics:
- **Test set**: 34,462 CAIL cases
- **Recall@10**: 2.10% (Dense), 1.69% (Hybrid)
- **Latency**: 92.6ms (Dense), 7762.2ms (Hybrid)
- **Speed advantage**: Dense is 83.8x faster

### Key Insights for Discussion:
- Dense retrieval outperforms hybrid despite simpler approach
- Significant speed advantage makes dense practical for real-time use
- BM25 integration (hybrid) adds overhead without improving recall

## Next Steps 🚀

1. **View graphs**:
   ```bash
   ls -lh experiments/visualizations/
   ```

2. **Include in thesis**:
   - Copy PNG files to thesis figures folder
   - Reference metrics from tables

3. **Run more experiments** (if needed):
   ```bash
   python scripts/eval_retrieval_chunks.py
   ```

4. **Share results**:
   ```bash
   # Copy all to local machine
   scp -r user@server:~/thesis/experiments/visualizations/ ./thesis_results/
   ```
