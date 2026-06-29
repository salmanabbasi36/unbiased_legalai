# Unbiased Legal AI

Legal multi-agent system for Chinese criminal case judgment prediction with retrieval augmentation and fairness-focused improvements.

## Overview

This project explores a courtroom-style multi-agent workflow with separate prosecution, defense, and judge agents. It combines legal retrieval, prompt engineering, and evaluation scripts for comparing different reasoning modes and measuring bias reduction.

## What’s Included

- Multi-agent courtroom simulation in `courtroom_simulation.py`
- Retrieval and evaluation utilities in `scripts/`
- Experiment summaries and analysis in `experiments/`
- Thesis planning and documentation in `docs/` and `THESIS_STRUCTURE_MAP.md`

## Main Scripts

- `build_sweep_subset.py` - build a smaller experiment subset
- `interactive_search.py` - run interactive retrieval/search
- `evaluate_retrieval.py` - evaluate retrieval results
- `run_pareto_sweep.py` - run sweep-style experiment comparisons
- `show_results.py` and `show_results_complete.py` - inspect outputs

## Repository Layout

- `docs/` - evaluation and system design notes
- `scripts/` - preprocessing, retrieval, agent, and evaluation helpers
- `data/` - raw and processed legal datasets, excluded from Git
- `indexes/` - FAISS and BM25 indexes, excluded from Git
- `outputs/` - generated predictions and summaries, excluded from Git
- `models/` - fine-tuned checkpoints and adapters, excluded from Git

## Quick Start

1. Create a Python environment from `environment.yml` or `requirements.txt`.
2. Prepare the data using the preprocessing scripts in `scripts/`.
3. Build retrieval indexes with the index-building scripts.
4. Run the courtroom simulation or evaluation scripts for the experiment you want to reproduce.

## Notes

- Large generated artifacts are intentionally ignored by `.gitignore`.
- The default branch is `main` and the GitHub remote is `origin`.
- See `THESIS_STRUCTURE_MAP.md` for the thesis-level chapter plan.
