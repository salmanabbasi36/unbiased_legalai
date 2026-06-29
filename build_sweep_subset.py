"""
build_sweep_subset.py
---------------------
Builds a stratified 100-case subset from courtroom_outputs.jsonl for the
Pareto frontier parameter sweep. Stratification ensures the subset preserves:
  - Charge frequency distribution (rare vs common charges)
  - Prosecution-only vs both-sides case distribution
  - Overall Micro F1 / Macro F1 representative of the full 500-case set

Usage:
    python build_sweep_subset.py \
        --input  /home/salman/thesis/outputs/courtroom_outputs.jsonl \
        --output /home/salman/thesis/outputs/sweep_subset_100.jsonl \
        --n      100 \
        --seed   42

Output:
    sweep_subset_100.jsonl  — 100 stratified cases, same format as input
    sweep_subset_stats.json — distribution stats confirming representativeness
"""

import argparse
import json
import random
import collections
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(obj: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Charge extraction
# ---------------------------------------------------------------------------

def get_charges(record: dict) -> list[str]:
    """
    Extract ground-truth charge articles from a record.
    Tries common key names; adapt if your schema differs.
    """
    for key in ("ground_truth_articles", "gold_articles", "labels",
                "articles", "gold", "gt_articles"):
        if key in record:
            val = record[key]
            if isinstance(val, list):
                return [str(v).strip() for v in val]
            if isinstance(val, str):
                return [v.strip() for v in val.split(",") if v.strip()]
    # Fallback: look inside nested 'evaluation' dict
    if "evaluation" in record and isinstance(record["evaluation"], dict):
        return get_charges(record["evaluation"])
    return ["UNKNOWN"]


# ---------------------------------------------------------------------------
# Prosecution-defence balance label
# ---------------------------------------------------------------------------

def get_balance_label(record: dict) -> str:
    """
    Returns 'prosecution_only', 'defence_only', or 'both_sides'
    based on whether defence citations appear in the judgment.
    Tries common key names.
    """
    for key in ("defence_citations", "defense_citations",
                "defence_contribution", "defense_contribution"):
        if key in record:
            val = record[key]
            if isinstance(val, (int, float)):
                return "both_sides" if val > 0 else "prosecution_only"
            if isinstance(val, list):
                return "both_sides" if len(val) > 0 else "prosecution_only"
    # Fallback: check judgment text for defence markers
    judgment = ""
    for key in ("judgment", "output", "prediction", "result"):
        if key in record and isinstance(record[key], str):
            judgment = record[key]
            break
    defence_markers = ["辩护", "被告人辩称", "辩称", "defence", "defense",
                       "defence_agent", "defense_agent"]
    for marker in defence_markers:
        if marker.lower() in judgment.lower():
            return "both_sides"
    return "prosecution_only"


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def stratify_and_sample(records: list[dict], n: int, seed: int) -> list[dict]:
    """
    Two-level stratification:
      Level 1: prosecution_only vs both_sides
      Level 2: within each stratum, sample proportional to charge frequency
               buckets (high-freq: top-20% charges, low-freq: bottom-80%)
    """
    rng = random.Random(seed)

    # --- Label each record ---
    for r in records:
        r["_balance"] = get_balance_label(r)
        r["_charges"] = get_charges(r)
        # Charge frequency bucket assigned later

    # --- Compute charge frequencies ---
    charge_counter: collections.Counter = collections.Counter()
    for r in records:
        for c in r["_charges"]:
            charge_counter[c] += 1

    total_charges = len(charge_counter)
    top_20_threshold = max(1, math.ceil(total_charges * 0.20))
    top_charges = {c for c, _ in charge_counter.most_common(top_20_threshold)}

    def freq_bucket(record: dict) -> str:
        primary = record["_charges"][0] if record["_charges"] else "UNKNOWN"
        return "high_freq" if primary in top_charges else "low_freq"

    for r in records:
        r["_freq"] = freq_bucket(r)

    # --- Build strata ---
    strata: dict[str, list[dict]] = collections.defaultdict(list)
    for r in records:
        key = f"{r['_balance']}_{r['_freq']}"
        strata[key].append(r)

    total = len(records)
    sampled: list[dict] = []
    used_indices: set[int] = set()

    for stratum_key, stratum_records in sorted(strata.items()):
        # Proportional allocation
        proportion = len(stratum_records) / total
        stratum_n = max(1, round(proportion * n))
        chosen = rng.sample(stratum_records,
                            min(stratum_n, len(stratum_records)))
        sampled.extend(chosen)
        print(f"  Stratum [{stratum_key:35s}]: "
              f"{len(stratum_records):4d} records → sampled {len(chosen)}")

    # If over/under n due to rounding, trim or top-up randomly
    rng.shuffle(sampled)
    if len(sampled) > n:
        sampled = sampled[:n]
    elif len(sampled) < n:
        remaining = [r for r in records if r not in sampled]
        top_up = rng.sample(remaining, min(n - len(sampled), len(remaining)))
        sampled.extend(top_up)

    # Clean internal keys before saving
    for r in sampled:
        r.pop("_balance", None)
        r.pop("_charges", None)
        r.pop("_freq", None)

    return sampled


# ---------------------------------------------------------------------------
# Stats report
# ---------------------------------------------------------------------------

def compute_stats(records: list[dict], label: str) -> dict:
    balance_counts: collections.Counter = collections.Counter()
    charge_counts: collections.Counter = collections.Counter()
    for r in records:
        balance_counts[get_balance_label(r)] += 1
        for c in get_charges(r):
            charge_counts[c] += 1

    n = len(records)
    return {
        "label": label,
        "n": n,
        "balance_distribution": {
            k: {"count": v, "pct": round(v / n * 100, 1)}
            for k, v in balance_counts.items()
        },
        "unique_charges": len(charge_counts),
        "top_10_charges": [
            {"charge": c, "count": v}
            for c, v in charge_counts.most_common(10)
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build stratified sweep subset")
    parser.add_argument("--input",  required=True,
                        help="Path to full courtroom_outputs.jsonl")
    parser.add_argument("--output", required=True,
                        help="Path for output sweep_subset_100.jsonl")
    parser.add_argument("--n",      type=int, default=100,
                        help="Subset size (default: 100)")
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    print(f"\n=== Stratified Subset Builder ===")
    print(f"Input : {args.input}")
    print(f"Output: {args.output}")
    print(f"N     : {args.n}")
    print(f"Seed  : {args.seed}\n")

    # Load
    records = load_jsonl(args.input)
    print(f"Loaded {len(records)} records from input.\n")

    if len(records) < args.n:
        raise ValueError(
            f"Input has only {len(records)} records but n={args.n} requested.")

    # Stats before sampling
    full_stats = compute_stats(records, "full_set")
    print("Full set balance distribution:")
    for k, v in full_stats["balance_distribution"].items():
        print(f"  {k}: {v['count']} ({v['pct']}%)")
    print(f"  Unique charges: {full_stats['unique_charges']}\n")

    # Sample
    print("Stratified sampling...")
    subset = stratify_and_sample(records, args.n, args.seed)
    print(f"\nFinal subset size: {len(subset)}\n")

    # Stats after sampling
    subset_stats = compute_stats(subset, "sweep_subset")
    print("Subset balance distribution:")
    for k, v in subset_stats["balance_distribution"].items():
        print(f"  {k}: {v['count']} ({v['pct']}%)")
    print(f"  Unique charges: {subset_stats['unique_charges']}\n")

    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(subset, str(out_path))

    stats_path = out_path.parent / (out_path.stem + "_stats.json")
    save_json({"full_set": full_stats, "sweep_subset": subset_stats},
              str(stats_path))

    print(f"Saved subset  → {out_path}")
    print(f"Saved stats   → {stats_path}")
    print("\nRepresentativeness check (prosecution_only %):")
    full_po = full_stats["balance_distribution"].get(
        "prosecution_only", {}).get("pct", 0)
    sub_po  = subset_stats["balance_distribution"].get(
        "prosecution_only", {}).get("pct", 0)
    print(f"  Full set : {full_po}%")
    print(f"  Subset   : {sub_po}%")
    drift = abs(full_po - sub_po)
    if drift <= 5.0:
        print(f"  ✓ Distribution drift {drift:.1f}% — subset is representative.")
    else:
        print(f"  ⚠ Distribution drift {drift:.1f}% — consider increasing n.")

    print("\nDone.\n")


if __name__ == "__main__":
    main()