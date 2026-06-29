#!/usr/bin/env python3
"""
run_pareto_sweep.py
-------------------
Pareto frontier sweep for prosecution/defence retrieval budget split.

Runs 6 configurations on the 100-case stratified subset, varying how many
retrieval chunks are allocated to prosecution-side vs defence-side context.
Total budget is kept constant so retrieval cost is identical across runs.

Usage:
    python run_pareto_sweep.py \
        --subset   /home/salman/thesis/outputs/sweep_subset_100.jsonl \
        --outdir   /home/salman/thesis/outputs/pareto_sweep \
        --pipeline /home/salman/thesis/scripts/run_courtroom_agents.py \
        --eval     /home/salman/thesis/scripts/eval_predictions_jsonl.py \
        --total_k  20

    # Dry run (prints commands without executing):
    python run_pareto_sweep.py --dry_run ...

IMPORTANT — BEFORE RUNNING:
    Set the two variable names at the top of PARAM_NAMES to match your
    actual config.yaml keys. Run the grep commands below to find them:

        grep -n "prosecution_k\\|defense_k\\|defence_k\\|budget\\|top_k" \\
            /home/salman/thesis/config.yaml

    Then update PROSECUTION_K_PARAM and DEFENCE_K_PARAM below.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime

# ============================================================
# !! SET THESE TO MATCH YOUR config.yaml PARAMETER NAMES !!
# ============================================================
PROSECUTION_K_PARAM = "prosecution_top_k"   # e.g. prosecution_top_k, pros_k, retrieval.prosecution.top_k
DEFENCE_K_PARAM     = "defense_top_k"       # e.g. defense_top_k, def_k,  retrieval.defense.top_k
# ============================================================

# 6 Pareto sweep configurations
# Total = prosecution_k + defence_k = constant (default 20)
# Ratio goes from prosecution-heavy → balanced → defence-heavy
SWEEP_CONFIGS = [
    {"name": "P90_D10", "label": "Prosecution-heavy (9:1)",   "pros_ratio": 0.90},
    {"name": "P80_D20", "label": "Prosecution-heavy (4:1)",   "pros_ratio": 0.80},
    {"name": "P70_D30", "label": "Slight pros bias (7:3)",    "pros_ratio": 0.70},
    {"name": "P60_D40", "label": "Mild balanced (3:2)",       "pros_ratio": 0.60},
    {"name": "P50_D50", "label": "Balanced (1:1)",            "pros_ratio": 0.50},
    {"name": "P40_D60", "label": "Defence-leaning (2:3)",     "pros_ratio": 0.40},
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_eval_metrics(eval_output_path):
    """Load metrics from eval script output JSON."""
    if not Path(eval_output_path).exists():
        return {}
    with open(eval_output_path, encoding="utf-8") as f:
        return json.load(f)


def patch_config(base_config_path, out_config_path, pros_k, def_k):
    """
    Write a modified config.yaml with updated per-side budget values.
    Handles both flat keys (prosecution_top_k: 16) and nested keys
    (retrieval: prosecution: top_k: 16).
    """
    import yaml
    with open(base_config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def set_nested(d, key_path, value):
        """Set a value using dot-separated key path."""
        keys = key_path.split(".")
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value

    set_nested(cfg, PROSECUTION_K_PARAM, pros_k)
    set_nested(cfg, DEFENCE_K_PARAM, def_k)

    with open(out_config_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

    return cfg


def run_cmd(cmd, log_path, dry_run=False):
    """Run a shell command, tee stdout+stderr to log_path."""
    print(f"\n  $ {' '.join(cmd)}")
    if dry_run:
        print("  [DRY RUN — not executing]")
        return 0
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log_f.write(line)
        proc.wait()
    return proc.returncode


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pareto sweep runner")
    parser.add_argument("--subset",   required=True,
                        help="Path to sweep_subset_100.jsonl")
    parser.add_argument("--outdir",   required=True,
                        help="Output directory for sweep results")
    parser.add_argument("--pipeline", required=True,
                        help="Path to run_courtroom_agents.py")
    parser.add_argument("--eval",     required=True,
                        help="Path to eval_predictions_jsonl.py")
    parser.add_argument("--config",   default="/home/salman/thesis/config.yaml",
                        help="Base config.yaml path")
    parser.add_argument("--total_k",  type=int, default=20,
                        help="Total retrieval budget (pros_k + def_k)")
    parser.add_argument("--dry_run",  action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--gpu",      default="4,5,6,7",
                        help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  PARETO SWEEP — {len(SWEEP_CONFIGS)} configurations")
    print(f"  Total retrieval budget: {args.total_k}")
    print(f"  Subset: {args.subset}")
    print(f"  Output: {outdir}")
    print(f"  GPU: {args.gpu}")
    print(f"{'='*60}\n")

    all_results = []
    sweep_start = time.time()

    for i, cfg_spec in enumerate(SWEEP_CONFIGS):
        pros_k = max(1, round(cfg_spec["pros_ratio"] * args.total_k))
        def_k  = args.total_k - pros_k

        run_name = cfg_spec["name"]
        run_dir  = outdir / run_name
        run_dir.mkdir(exist_ok=True)

        print(f"\n{'─'*60}")
        print(f"  Run {i+1}/{len(SWEEP_CONFIGS)}: {run_name}")
        print(f"  {cfg_spec['label']}")
        print(f"  prosecution_k={pros_k}  defence_k={def_k}")
        print(f"{'─'*60}")

        # --- Patch config ---
        patched_config = run_dir / "config_sweep.yaml"
        patch_config(args.config, str(patched_config), pros_k, def_k)
        print(f"  Config written → {patched_config}")

        # --- Run pipeline on subset ---
        pipeline_output = run_dir / "outputs.jsonl"
        pipeline_log    = run_dir / "pipeline.log"
        t0 = time.time()

        rc = run_cmd(
            cmd=[
                "python", args.pipeline,
                "--mode",   "full",
                "--input",  args.subset,
                "--output", str(pipeline_output),
                "--config", str(patched_config),
            ],
            log_path=str(pipeline_log),
            dry_run=args.dry_run,
        )

        pipeline_time = time.time() - t0
        if rc != 0 and not args.dry_run:
            print(f"  ⚠ Pipeline exited with code {rc} — check {pipeline_log}")

        # --- Run eval ---
        eval_output  = run_dir / "eval_results.json"
        eval_log     = run_dir / "eval.log"

        rc2 = run_cmd(
            cmd=[
                "python", args.eval,
                "--predictions", str(pipeline_output),
                "--output",      str(eval_output),
            ],
            log_path=str(eval_log),
            dry_run=args.dry_run,
        )

        # --- Load metrics ---
        metrics = load_eval_metrics(str(eval_output)) if not args.dry_run else {}

        result = {
            "run":            run_name,
            "label":          cfg_spec["label"],
            "prosecution_k":  pros_k,
            "defence_k":      def_k,
            "pros_ratio":     pros_k / args.total_k,
            "pipeline_time_s": round(pipeline_time, 1),
            # Core accuracy metrics
            "macro_f1":       metrics.get("macro_f1",       metrics.get("Macro_F1",       None)),
            "micro_f1":       metrics.get("micro_f1",       metrics.get("Micro_F1",       None)),
            "cite_p":         metrics.get("cite_p",         metrics.get("citation_precision", None)),
            "cite_r":         metrics.get("cite_r",         metrics.get("citation_recall",    None)),
            # Fairness metrics
            "bias_score":     metrics.get("bias_score",     metrics.get("side_balance_bias",  None)),
            "defence_rate":   metrics.get("defence_contribution_rate",
                              metrics.get("defence_rate",   None)),
            "both_sides_pct": metrics.get("both_sides_pct", metrics.get("both_sides_cases", None)),
            "raw_metrics":    metrics,
        }
        all_results.append(result)

        print(f"\n  ✓ Run {run_name} complete ({pipeline_time/60:.1f} min)")
        if metrics:
            print(f"    Micro F1   : {result['micro_f1']}")
            print(f"    Macro F1   : {result['macro_f1']}")
            print(f"    Cite-P     : {result['cite_p']}")
            print(f"    Cite-R     : {result['cite_r']}")
            print(f"    Bias Score : {result['bias_score']}")
            print(f"    Defence %  : {result['defence_rate']}")

        # Save running results after each run (crash safety)
        save_json(all_results, str(outdir / "sweep_results_running.json"))

    # -------------------------------------------------------------------------
    # Final summary table
    # -------------------------------------------------------------------------
    total_time = time.time() - sweep_start
    print(f"\n\n{'='*70}")
    print(f"  SWEEP COMPLETE — total time: {total_time/3600:.1f} hours")
    print(f"{'='*70}")
    print(f"\n{'Run':<12} {'ProsK':>5} {'DefK':>5} {'MacroF1':>8} {'MicroF1':>8} "
          f"{'CiteP':>7} {'CiteR':>7} {'Bias':>6} {'Def%':>6}")
    print("─" * 70)
    for r in all_results:
        print(f"{r['run']:<12} {r['prosecution_k']:>5} {r['defence_k']:>5} "
              f"{str(r['macro_f1'] or 'N/A'):>8} {str(r['micro_f1'] or 'N/A'):>8} "
              f"{str(r['cite_p'] or 'N/A'):>7} {str(r['cite_r'] or 'N/A'):>7} "
              f"{str(r['bias_score'] or 'N/A'):>6} {str(r['defence_rate'] or 'N/A'):>6}")

    save_json(all_results, str(outdir / "sweep_results_final.json"))
    print(f"\nFull results saved → {outdir / 'sweep_results_final.json'}")

    # -------------------------------------------------------------------------
    # Identify Pareto-optimal points
    # -------------------------------------------------------------------------
    complete = [r for r in all_results
                if r["micro_f1"] is not None and r["bias_score"] is not None]
    if len(complete) >= 2:
        print(f"\n{'─'*70}")
        print("  PARETO ANALYSIS")
        print("  Pareto-optimal = no other point has both higher Micro F1 AND lower bias")
        pareto = []
        for r in complete:
            dominated = any(
                other["micro_f1"]   >= r["micro_f1"] and
                other["bias_score"] <= r["bias_score"] and
                other != r
                for other in complete
            )
            if not dominated:
                pareto.append(r)
        print(f"\n  Pareto-optimal operating points ({len(pareto)}):")
        for r in pareto:
            print(f"    {r['run']:12s} — Micro F1: {r['micro_f1']:.3f}, "
                  f"Bias: {r['bias_score']:.3f}, Defence%: {r['defence_rate']}")
        print(f"\n  → Recommend running full 500-case eval on:")
        if pareto:
            # Best accuracy on Pareto frontier
            best_acc  = max(pareto, key=lambda x: x["micro_f1"])
            # Best fairness on Pareto frontier
            best_fair = min(pareto, key=lambda x: x["bias_score"])
            print(f"    1. {best_acc['run']}  (best accuracy on frontier)")
            if best_acc["run"] != best_fair["run"]:
                print(f"    2. {best_fair['run']}  (best fairness on frontier)")
            save_json(
                {"pareto_points": pareto,
                 "recommended_full_runs": [best_acc["run"], best_fair["run"]]},
                str(outdir / "pareto_analysis.json")
            )
    print(f"\nDone.\n")


if __name__ == "__main__":
    main()
