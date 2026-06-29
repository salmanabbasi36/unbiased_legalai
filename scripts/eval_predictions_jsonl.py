#!/usr/bin/env python3
"""
Evaluation script for courtroom_outputs.jsonl.
Metrics: Macro F1, Micro F1, Citation Precision, Citation Recall, Consistency Rate.
Compares all 4 ablation modes in a single table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import re

from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from parse_labels import labels_to_article_ids


def load_config(path: str | None = None) -> dict:
    if path is None:
        path = str(REPO_ROOT / "config.yaml")
    with open(path) as f:
        import yaml
        return yaml.safe_load(f)


def load_outputs(path: str, mode: str | None = None, split: str | None = None) -> list:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if mode and e.get("mode") != mode:
                continue
            if split and e.get("split") != split:
                continue
            entries.append(e)
    return entries

def normalize_article_id(s: str) -> str:
    """
    Normalize article ID variants to canonical form.
    '中华人民共和国刑法第234条' → '刑法第234条'
    '刑法第234条第1款' → '刑法第234条'
    '第234条' → '刑法第234条'  (assume 刑法 if unspecified)
    '刑法234条' → '刑法第234条'
    """
    s = s.strip()
    # Remove 中华人民共和国
    s = s.replace('中华人民共和国', '')
    # Remove sub-clause references
    s = re.sub(r'第[一二三四五六七八九十百千]+款.*', '', s)
    s = re.sub(r'第\d+款.*', '', s)
    # Ensure 第 before number
    s = re.sub(r'([法])\s*(\d+)\s*条', r'\1第\2条', s)
    # If starts with 第, prepend 刑法
    if s.startswith('第') and '法' not in s:
        s = '刑法' + s
    return s.strip()

def compute_metrics(entries: list) -> dict | None:
    if not entries:
        return None

    y_true = [e["ground_truth_articles"] for e in entries]
    y_pred = []
    for e in entries:
        judge = e.get("judge", {})
        if "error" in judge:
            y_pred.append([])
        else:
            y_pred.append(judge.get("cited_articles", []))

    mlb = MultiLabelBinarizer()
    mlb.fit(y_true + y_pred)
    Y_true = mlb.transform(y_true)
    Y_pred = mlb.transform(y_pred)

    macro_f1 = f1_score(Y_true, Y_pred, average='macro', zero_division=0)
    micro_f1 = f1_score(Y_true, Y_pred, average='micro', zero_division=0)

    cite_p, cite_r = [], []
    for e in entries:
        pred_arts = set(e.get("judge", {}).get("cited_articles", []))
        true_arts = set(e["ground_truth_articles"])
        if pred_arts:
            cite_p.append(len(pred_arts & true_arts) / len(pred_arts))
        if true_arts:
            cite_r.append(len(pred_arts & true_arts) / len(true_arts))

    consist_entries = [e for e in entries if isinstance(e.get("consistency_flag"), bool)]
    consistency_rate = (
        sum(1 for e in consist_entries if not e["consistency_flag"]) / len(consist_entries)
        if consist_entries else None
    )

    error_rate = sum(1 for e in entries if "error" in e.get("judge", {})) / len(entries)

    return {
        "n_cases": len(entries),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "citation_precision": round(sum(cite_p) / len(cite_p), 4) if cite_p else None,
        "citation_recall": round(sum(cite_r) / len(cite_r), 4) if cite_r else None,
        "consistency_rate": round(consistency_rate, 4) if consistency_rate is not None else None,
        "llm_error_rate": round(error_rate, 4)
    }


def fmt(v, decimals: int = 4) -> str:
    return f"{v:.{decimals}f}" if v is not None else "  N/A  "


def print_table(all_metrics: dict) -> None:
    modes = ["zero_shot", "rag_only", "agents_no_rag", "full"]
    labels = {
        "zero_shot": "Zero-shot (baseline)",
        "rag_only": "RAG-only",
        "agents_no_rag": "Agents, no RAG",
        "full": "Full System (RAG+Agents)"
    }
    w = 26
    print("\n" + "=" * 80)
    print("THESIS RESULTS TABLE — CAIL-Long Criminal")
    print("=" * 80)
    print(f"{'Configuration':<{w}} | {'MacroF1':>8} | {'MicroF1':>8} | "
          f"{'Cite-P':>7} | {'Cite-R':>7} | {'Consist':>8} | {'N':>6}")
    print("-" * 80)
    for m in modes:
        r = all_metrics.get(m)
        if r:
            print(f"{labels[m]:<{w}} | {fmt(r['macro_f1']):>8} | {fmt(r['micro_f1']):>8} | "
                  f"{fmt(r['citation_precision']):>7} | {fmt(r['citation_recall']):>7} | "
                  f"{fmt(r['consistency_rate']):>8} | {r['n_cases']:>6}")
    print("=" * 80)


def eval_fairness(entries):
    """
    Fairness metrics — novel contribution, supervised baselines cannot report these.

    1. Side-balance bias: Does judge cite prosecution articles more than defense?
    2. Consistency rate: Already computed — reuse from existing eval.
    3. Defense contribution rate: Did defense add articles judge used?
    """
    side_bias_scores = []
    defense_contribution = []
    prosecutor_only = []
    defense_only = []
    both_sides = []

    for e in entries:
        if e.get('mode') not in ('full', 'agents_no_rag'):
            continue
        if 'error' in e.get('judge', {}):
            continue

        judge_arts = set(e['judge'].get('cited_articles', []) or
                        e['judge'].get('final_charges', []))
        prosecutor_arts = set(e.get('prosecutor', {}).get('supporting_articles', []) or
                             e.get('prosecutor', {}).get('charges', []))
        # Extract article IDs from defense output — check multiple fields
        defense_art_ids = set()

        # Check mitigating_factors text for embedded article IDs
        for factor in e.get('defense', {}).get('mitigating_factors', []):
            found = re.findall(r'刑法第\d+条', str(factor))
            defense_art_ids.update(found)

        # Also check defense cited_articles field if present
        for art in e.get('defense', {}).get('cited_articles', []):
            if '刑法' in str(art):
                defense_art_ids.add(art)

        # Also check defense supporting_articles field if present  
        for art in e.get('defense', {}).get('supporting_articles', []):
            if '刑法' in str(art):
                defense_art_ids.add(art)

        # Extract from rebuttal text too
        rebuttal = e.get('defense', {}).get('rebuttal', '')
        found = re.findall(r'刑法第\d+条', str(rebuttal))
        defense_art_ids.update(found)

        defense_arts = defense_art_ids

        if not judge_arts:
            continue

        # Side balance: overlap with prosecution vs defense
        pro_overlap = len(judge_arts & prosecutor_arts)
        def_overlap = len(judge_arts & defense_arts)
        total_overlap = pro_overlap + def_overlap

        if total_overlap > 0:
            # Bias score: 1.0 = fully prosecution, 0.0 = fully defense, 0.5 = balanced
            bias = pro_overlap / total_overlap
            side_bias_scores.append(bias)

        # Defense contribution: articles in judge output from defense but NOT prosecution
        def_unique_in_verdict = judge_arts & defense_arts - prosecutor_arts
        defense_contribution.append(1 if def_unique_in_verdict else 0)

        # Categorize cases
        if pro_overlap > 0 and def_overlap == 0:
            prosecutor_only.append(1)
        elif def_overlap > 0 and pro_overlap == 0:
            defense_only.append(1)
        elif pro_overlap > 0 and def_overlap > 0:
            both_sides.append(1)

    n = len(side_bias_scores)
    if n == 0:
        return {}

    avg_bias = sum(side_bias_scores) / n
    def_contrib = sum(defense_contribution) / len(defense_contribution) if defense_contribution else 0

    return {
        "n_cases_evaluated": n,
        "side_balance_bias": round(avg_bias, 4),
        "side_balance_interpretation": (
            "strongly prosecution-biased" if avg_bias > 0.75 else
            "moderately prosecution-biased" if avg_bias > 0.6 else
            "balanced" if avg_bias > 0.4 else
            "moderately defense-biased"
        ),
        "defense_contribution_rate": round(def_contrib, 4),
        "prosecution_only_rate": round(len(prosecutor_only) / n, 4),
        "defense_only_rate": round(len(defense_only) / n, 4),
        "both_sides_rate": round(len(both_sides) / n, 4)
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_path = cfg["output"]["courtroom_outputs"]
    if not os.path.isabs(out_path):
        out_path = os.path.join(REPO_ROOT, out_path)

    all_entries = []
    all_metrics = {}
    for mode in ["zero_shot", "rag_only", "agents_no_rag", "full"]:
        entries = load_outputs(out_path, mode=mode, split=args.split)
        if entries:
            all_metrics[mode] = compute_metrics(entries)
            all_entries.extend(entries)
            print(f"[{mode}] loaded {len(entries)} entries")
        else:
            print(f"[{mode}] no entries found — run run_courtroom_agents.py --mode {mode} first")

    print_table(all_metrics)

    # Print fairness metrics
    print("\n" + "=" * 80)
    print("FAIRNESS ANALYSIS")
    print("=" * 80)
    fairness = eval_fairness(all_entries)
    if fairness:
        print(f"Side-Balance Bias Score : {fairness['side_balance_bias']:.4f}  "
              f"({fairness['side_balance_interpretation']})")
        print(f"  (1.0 = fully prosecution, 0.5 = balanced, 0.0 = fully defense)")
        print(f"Defense Contribution    : {fairness['defense_contribution_rate']:.4f}  "
              f"({fairness['defense_contribution_rate']*100:.1f}% of cases defense added unique articles)")
        print(f"Prosecution-only cases  : {fairness['prosecution_only_rate']*100:.1f}%")
        print(f"Defense-only cases      : {fairness['defense_only_rate']*100:.1f}%")
        print(f"Both sides cited        : {fairness['both_sides_rate']*100:.1f}%")
    print("=" * 80)

    # Build results summary and add fairness
    results_summary = dict(all_metrics)
    results_summary["fairness"] = fairness

    summary_path = cfg["output"]["eval_summary"]
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(REPO_ROOT, summary_path)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
