# Quick Command Reference

## System Verification ✅

```bash
# Fast health check (5 seconds)
python quick_check.py

# See complete system status and metrics
python final_summary.py
```

## Test Retrieval 🔍

```bash
# Live retrieval test with 3 Chinese legal queries
python test_retrieval.py

# View formatted results summary
python show_results.py
```

## Current Experiments 📊

```bash
# View all experiment results
python view_experiments.py

# List experiment files
ls -lh experiments/*/

# View detailed metrics
cat experiments/retrieval_results/test_metrics.json | python -m json.tool
```

## Files Created

| File | Purpose |
|------|---------|
| `quick_check.py` | Fast health check (Python, packages, data) |
| `test_retrieval.py` | Live retrieval test with sample queries |
| `show_results.py` | Formatted results summary |
| `view_experiments.py` | Display experiment metrics |
| `final_summary.py` | Complete system status report |

## System Status ✨

✅ **FAISS Index**: 32,780 vectors (1024-dim)  
✅ **Model**: BAAI/bge-m3  
✅ **Knowledge Base**: 1,013 law articles  
✅ **Test Set**: 34,462 CAIL cases  
✅ **Performance**: ~100ms per query  

## Next Steps

1. **Test with your queries**: Edit `test_retrieval.py` and change the `test_queries` list
2. **Run experiments**: Use scripts in `scripts/` directory
3. **Analyze results**: Check `experiments/` folders
