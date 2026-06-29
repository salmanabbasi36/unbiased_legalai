#!/usr/bin/env python3
"""
Interactive Legal AI Courtroom — LangChain agents.
Give a case in Chinese or English, get full verdict.

Usage:
    python scripts/courtroom_interactive.py
    python scripts/courtroom_interactive.py --case "被告人张某盗窃..."
    python scripts/courtroom_interactive.py --case_file my_case.txt
    python scripts/courtroom_interactive.py --case "..." --output result.json
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import yaml
import torch
from sentence_transformers import SentenceTransformer

from eval_retrieval_hybrid import retrieve, init_retrieval
from agents import (
    ProsecutorAgent,
    DefenseAgent,
    JudgeAgent,
    DeepSeekLLM,
)
from agents.utils import detect_language, format_result

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def build_context(retrieved: list, lang: str, statute_limit: int = 15, precedent_limit: int = 5) -> tuple:
    statutes = [c for c in retrieved if c.get("source") == "statute"]
    precedents = [c for c in retrieved if c.get("source") == "precedent"]

    statute_ctx = "\n".join(
        f"[{c.get('article_id', '?')}]: {c.get('text', '')}"
        for c in statutes[:statute_limit]
    ) or (
        "(No relevant statutes)" if lang == "en" else "（未检索到相关法条）"
    )

    precedent_ctx = "\n".join(
        f"[{'Case' if lang == 'en' else '先例'}{i + 1}|"
        f"{'Articles' if lang == 'en' else '法条'}:{','.join(c.get('article_ids', [])[:3])}]: "
        f"{c.get('text', '')[:200]}"
        for i, c in enumerate(precedents[:precedent_limit])
    ) or (
        "(No relevant precedents)" if lang == "en" else "（未检索到相关先例）"
    )

    return statute_ctx, precedent_ctx


def _dedupe_docs(docs: list, key_fields: tuple) -> list:
    seen = set()
    out = []
    for d in docs:
        key = tuple(str(d.get(k, "")) for k in key_fields)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def build_balanced_side_contexts(case_input: str, embed_model, cfg: dict, lang: str):
    """Build separate, equal-budget retrieval contexts for prosecution and defense."""
    pro_query = f"{case_input} 定罪 构成要件 量刑 法条"
    def_query = f"{case_input} 从轻 减轻 免除 自首 未遂 从犯 缓刑 赔偿 谅解 法条"

    pro_retrieved = retrieve(pro_query[:2000], embed_model, cfg)
    def_retrieved = retrieve(def_query[:2000], embed_model, cfg)

    # Equal budgets per side
    side_statute_limit = 8
    side_precedent_limit = 3

    pro_stat_ctx, pro_pre_ctx = build_context(
        pro_retrieved, lang, statute_limit=side_statute_limit, precedent_limit=side_precedent_limit
    )
    def_stat_ctx, def_pre_ctx = build_context(
        def_retrieved, lang, statute_limit=side_statute_limit, precedent_limit=side_precedent_limit
    )

    merged = _dedupe_docs(pro_retrieved + def_retrieved, ("source", "article_id", "case_id", "text"))
    judge_stat_ctx, judge_pre_ctx = build_context(merged, lang, statute_limit=16, precedent_limit=6)

    return {
        "prosecutor": (pro_stat_ctx, pro_pre_ctx),
        "defense": (def_stat_ctx, def_pre_ctx),
        "judge": (judge_stat_ctx, judge_pre_ctx),
        "retrieved_prosecution": pro_retrieved,
        "retrieved_defense": def_retrieved,
        "retrieved_merged": merged,
    }
def run_case(
    case_input: str,
    cfg: dict,
    llm: DeepSeekLLM,
    embed_model,
    verbose: bool = True,
) -> dict:
    """Run one case through the full pipeline. Returns result dict."""
    lang = detect_language(case_input)
    if verbose:
        label = "English" if lang == "en" else "中文 (Chinese)"
        print(f"\n[INFO] Language detected: {label}")
        print("[INFO] Retrieving relevant statutes and precedents...")

    contexts = build_balanced_side_contexts(case_input[:2000], embed_model, cfg, lang)
    pro_statute_ctx, pro_precedent_ctx = contexts["prosecutor"]
    def_statute_ctx, def_precedent_ctx = contexts["defense"]
    judge_statute_ctx, judge_precedent_ctx = contexts["judge"]

    prosecutor = ProsecutorAgent(llm, lang)
    defense = DefenseAgent(llm, lang)
    judge = JudgeAgent(llm, lang)

    if verbose:
        print("[INFO] Prosecutor analyzing case...")
    prosecutor_out = prosecutor.run(case_input[:2000], pro_statute_ctx, pro_precedent_ctx)

    if verbose:
        print("[INFO] Defense preparing rebuttal...")
    defense_out = defense.run(
        case_input[:2000], def_statute_ctx, def_precedent_ctx, prosecutor_out
    )

    if verbose:
        print("[INFO] Judge deliberating...")
    judge_out = judge.run(
        case_input[:2000],
        prosecutor_out,
        defense_out,
        judge_statute_ctx,
        judge_precedent_ctx,
    )

    if verbose:
        print(format_result(prosecutor_out, defense_out, judge_out, lang))

    return {
        "input": case_input,
        "language": lang,
        "prosecutor": prosecutor_out,
        "defense": defense_out,
        "judge": judge_out,
        "retrieved_statutes": [c for c in contexts["retrieved_merged"] if c.get("source") == "statute"],
        "retrieved_precedents": [
            c for c in contexts["retrieved_merged"] if c.get("source") == "precedent"
        ],
        "retrieved_prosecution": contexts["retrieved_prosecution"],
        "retrieved_defense": contexts["retrieved_defense"],
    }


def interactive_mode(cfg: dict, llm: DeepSeekLLM, embed_model):
    print("\n" + "=" * 60)
    print("  Legal AI Courtroom — Interactive Mode")
    print("  法律AI法庭模拟 — 交互模式")
    print("=" * 60)
    print("Enter case facts in Chinese or English.")
    print("输入案件事实（中文或英文均可）。")
    print("Type 'quit' / 输入'退出' to exit.\n")

    while True:
        print(">>> ", end="", flush=True)
        try:
            case_input = input().strip()
        except EOFError:
            print("\nGoodbye / 再见")
            break

        if not case_input:
            continue
        if case_input.lower() in ("quit", "exit", "退出", "q"):
            print("Goodbye / 再见")
            break

        try:
            run_case(case_input, cfg, llm, embed_model, verbose=True)
        except KeyboardInterrupt:
            print("\n[Interrupted]")
        except Exception as e:
            print(f"[ERROR] {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive Legal AI Courtroom — LangChain agents"
    )
    parser.add_argument(
        "case_positional",
        nargs="?",
        default=None,
        help="Case facts (positional shorthand; equivalent to --case)",
    )
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Case facts as string",
    )
    parser.add_argument(
        "--case_file",
        type=str,
        default=None,
        help="Path to .txt file with case facts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save JSON result to this path",
    )
    args = parser.parse_args()

    if args.case and args.case_positional:
        parser.error("Provide case text using either --case or positional input, not both")
    if not args.case and args.case_positional:
        args.case = args.case_positional

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print("[INFO] Loading LLM (can take 30-90s on first run)...")
    if torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[INFO] CUDA visible device: {gpu_name} | VRAM: {total_vram:.1f} GB")
    else:
        total_vram = 0
        print("[INFO] CUDA not available; using CPU mode")

    if total_vram >= 28:
        path = cfg["models"]["llm"]
    elif total_vram >= 16:
        path = cfg["models"]["llm_7b_fallback"]
    else:
        path = cfg["models"]["llm_alt_fallback"]

    print(f"[INFO] Selected LLM path: {path}")

    llm = DeepSeekLLM(
        model_path=path,
        max_new_tokens=cfg["generation"]["max_new_tokens"],
        repetition_penalty=cfg["generation"]["repetition_penalty"],
    )
    try:
        llm.load()
    except RuntimeError as e:
        err_msg = str(e).lower()
        if "conversion" in err_msg or "weights" in err_msg or "state_dict" in err_msg:
            fallback_path = cfg["models"]["llm_7b_fallback"]
            logger.warning(
                "14B load failed (%s); falling back to 7B: %s",
                e.args[0][:80] if e.args else str(e)[:80],
                fallback_path,
            )
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            llm = DeepSeekLLM(
                model_path=fallback_path,
                max_new_tokens=cfg["generation"]["max_new_tokens"],
                repetition_penalty=cfg["generation"]["repetition_penalty"],
            )
            llm.load()
        else:
            raise

    # Allow CPU FAISS when faiss-gpu is not installed so retrieval still works
    os.environ["ALLOW_CPU_FAISS"] = "1"

    print("[INFO] Loading embedding model (can take 10-60s)...")
    print(f"[INFO] Embedder path: {cfg['models']['embedder']}")
    try:
        embed_model = SentenceTransformer(cfg["models"]["embedder"], device="cuda")
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        logger.warning("Embedder OOM on CUDA (%s); using CPU for retrieval.", e)
        torch.cuda.empty_cache()
        embed_model = SentenceTransformer(cfg["models"]["embedder"], device="cpu")
    init_retrieval(cfg, embed_model=embed_model)

    if args.case_file:
        with open(args.case_file, encoding="utf-8") as f:
            case_input = f.read().strip()
        result = run_case(case_input, cfg, llm, embed_model, verbose=True)
    elif args.case:
        result = run_case(args.case, cfg, llm, embed_model, verbose=True)
    else:
        interactive_mode(cfg, llm, embed_model)
        return

    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Result saved to {args.output}")


if __name__ == "__main__":
    main()
