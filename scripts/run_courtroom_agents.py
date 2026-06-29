#!/usr/bin/env python3
"""
Multi-agent courtroom simulation pipeline.
Prosecutor → Defense → Judge
Modes: full, zero_shot, rag_only, agents_no_rag
"""
import argparse
import json
import os
import sys
import torch
import numpy as np
import logging
from datetime import datetime

assert torch.cuda.is_available(), "[FATAL] CUDA not available."
torch.backends.cuda.matmul.allow_tf32 = True

sys.path.insert(0, os.path.dirname(__file__))
from parse_labels import labels_to_article_ids
from agents.base_llm import DeepSeekLLM
from agents.prosecutor_agent import ProsecutorAgent
from agents.defense_agent import DefenseAgent
from agents.judge_agent import JudgeAgent
from agents.utils import detect_language

# ── Config & logging ──────────────────────────────────────────────────────────
import yaml, random

def load_config(path="/home/salman/thesis/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def set_seeds(seed=42):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def setup_logger(name, log_dir="/home/salman/thesis/logs"):
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(f"{log_dir}/{name}_{ts}.log"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="/home/salman/thesis/config.yaml")
parser.add_argument("--split", choices=["dev", "test"], default="dev")
parser.add_argument("--mode",
                    choices=["full", "zero_shot", "rag_only", "agents_no_rag"],
                    default="full")
parser.add_argument("--max_cases", type=int, default=None)
args = parser.parse_args()

cfg = load_config(args.config)
set_seeds(cfg["reproducibility"]["seed"])
logger = setup_logger(f"courtroom_{args.mode}_{args.split}")

# ── LLM loading ───────────────────────────────────────────────────────────────
def load_llm(cfg):
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_vram >= 28:
        path = cfg["models"]["llm"]
    elif total_vram >= 16:
        path = cfg["models"]["llm_7b_fallback"]
    else:
        path = cfg["models"]["llm_alt_fallback"]

    logger.info("VRAM: %.1fGB → %s", total_vram, os.path.basename(path))
    llm = DeepSeekLLM(
        model_path=path,
        max_new_tokens=cfg["generation"]["max_new_tokens"],
        repetition_penalty=cfg["generation"]["repetition_penalty"],
    )
    try:
        llm.load()
    except Exception as e:
        err_msg = str(e).lower()
        if "out of memory" not in err_msg and "missing" not in err_msg and "unexpected" not in err_msg and "runtimeerror" not in err_msg:
            raise
        logger.warning(
            "Loading '%s' failed (%s); falling back to 7B 4-bit.",
            os.path.basename(path), e,
        )
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        path = cfg["models"]["llm_7b_fallback"]
        llm = DeepSeekLLM(
            model_path=path,
            max_new_tokens=cfg["generation"]["max_new_tokens"],
            repetition_penalty=cfg["generation"]["repetition_penalty"],
        )
        llm.load()
    return llm, os.path.basename(path)


llm, llm_name = load_llm(cfg)

# ── Retriever ─────────────────────────────────────────────────────────────────
retriever = None
if args.mode in ("full", "rag_only"):
    from sentence_transformers import SentenceTransformer
    from eval_retrieval_hybrid import retrieve

    try:
        embed_model = SentenceTransformer(cfg["models"]["embedder"], device="cuda")
    except Exception as e:
        if "out of memory" not in str(e).lower():
            raise
        logger.warning("Embedder OOM on CUDA (%s); using CPU for retrieval.", e)
        torch.cuda.empty_cache()
        os.environ["ALLOW_CPU_FAISS"] = "1"  # allow CPU FAISS when embedder is on CPU
        embed_model = SentenceTransformer(cfg["models"]["embedder"], device="cpu")

    def retriever(fact_text: str) -> list:
        return retrieve(fact_text, embed_model, cfg)
    logger.info("Retrieval pipeline loaded")

# ── Context builder ───────────────────────────────────────────────────────────
def build_context(retrieved: list, statute_limit: int = 15, precedent_limit: int = 5) -> tuple:
    statutes   = [c for c in retrieved if c.get("source") == "statute"]
    precedents = [c for c in retrieved if c.get("source") == "precedent"]

    statute_ctx = "\n".join(
        f"[{c.get('article_id','?')}]: {c.get('text','（条文原文待补充）')}"
        for c in statutes[:statute_limit]
    ) or "（未检索到相关法条）"

    precedent_ctx = "\n".join(
        f"[先例{i+1}|适用法条:{','.join(c.get('article_ids',[])[:3])}]: {c.get('text','')[:200]}"
        for i, c in enumerate(precedents[:precedent_limit])
    ) or "（未检索到相关先例）"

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


def build_balanced_side_contexts(fact_text: str):
    """Separate retrieval for prosecution/defense and equal budget context."""
    pro_query = f"{fact_text} 定罪 构成要件 量刑 法条"
    def_query = f"{fact_text} 从轻 减轻 免除 自首 未遂 从犯 缓刑 赔偿 谅解 法条"

    pro_retrieved = retriever(pro_query) if retriever else []
    def_retrieved = retriever(def_query) if retriever else []

    pro_stat_ctx, pro_pre_ctx = build_context(pro_retrieved, statute_limit=8, precedent_limit=3)
    def_stat_ctx, def_pre_ctx = build_context(def_retrieved, statute_limit=8, precedent_limit=3)

    merged = _dedupe_docs(pro_retrieved + def_retrieved, ("source", "article_id", "case_id", "text"))
    judge_stat_ctx, judge_pre_ctx = build_context(merged, statute_limit=16, precedent_limit=6)

    return {
        "prosecutor": (pro_stat_ctx, pro_pre_ctx),
        "defense": (def_stat_ctx, def_pre_ctx),
        "judge": (judge_stat_ctx, judge_pre_ctx),
        "retrieved_prosecution": pro_retrieved,
        "retrieved_defense": def_retrieved,
        "retrieved_merged": merged,
    }
# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    split_file = cfg["data"]["cail_dev"] if args.split == "dev" else cfg["data"]["cail_test"]
    cases = []
    with open(split_file) as f:
        for line in f:
            cases.append(json.loads(line))
    if args.max_cases:
        cases = cases[:args.max_cases]
        logger.info(f"Debug mode: {args.max_cases} cases")
    logger.info(f"Mode='{args.mode}' | {len(cases)} {args.split} cases | {llm_name}")

    out_path = cfg["output"]["courtroom_outputs"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    for i, case in enumerate(cases):
        fact_text = case["fact"][:2000]
        labels = case.get("labels", [])
        gt_articles = labels_to_article_ids(labels)
        case_id = str(case["case_id"])
        lang = detect_language(fact_text)

        if args.mode in ("zero_shot", "agents_no_rag"):
            contexts = {
                "prosecutor": ("", ""),
                "defense": ("", ""),
                "judge": ("", ""),
                "retrieved_prosecution": [],
                "retrieved_defense": [],
                "retrieved_merged": [],
            }
        else:
            contexts = build_balanced_side_contexts(fact_text)

        prosecutor_agent = ProsecutorAgent(llm, lang)
        defense_agent = DefenseAgent(llm, lang)
        judge_agent = JudgeAgent(llm, lang)

        if args.mode == "zero_shot":
            prosecutor_out = {}
            defense_out = {}
            judge_out = judge_agent.run(
                fact_text,
                {"message": "（无检察官论点）"},
                {"message": "（无辩护意见）"},
                contexts["judge"][0],
                contexts["judge"][1],
            )
        elif args.mode == "rag_only":
            prosecutor_out = {}
            defense_out = {}
            judge_out = judge_agent.run(
                fact_text,
                {"message": "（无检察官论点）"},
                {"message": "（无辩护意见）"},
                contexts["judge"][0],
                contexts["judge"][1],
            )
        elif args.mode == "agents_no_rag":
            prosecutor_out = prosecutor_agent.run(fact_text, contexts["prosecutor"][0], contexts["prosecutor"][1])
            defense_out = defense_agent.run(
                fact_text, contexts["defense"][0], contexts["defense"][1], prosecutor_out
            )
            judge_out = judge_agent.run(
                fact_text, prosecutor_out, defense_out, contexts["judge"][0], contexts["judge"][1]
            )
        else:
            prosecutor_out = prosecutor_agent.run(
                fact_text, contexts["prosecutor"][0], contexts["prosecutor"][1]
            )
            defense_out = defense_agent.run(
                fact_text, contexts["defense"][0], contexts["defense"][1], prosecutor_out
            )
            judge_out = judge_agent.run(
                fact_text, prosecutor_out, defense_out, contexts["judge"][0], contexts["judge"][1]
            )

        for agent_name, out in [
            ("prosecutor", prosecutor_out),
            ("defense", defense_out),
            ("judge", judge_out),
        ]:
            if isinstance(out, dict) and out.get("error"):
                try:
                    with open(cfg["output"]["failed_outputs"], "a") as f:
                        f.write(
                            json.dumps(
                                {"agent": agent_name, "error": out.get("error")},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                except Exception:
                    pass

        consistency_flag = False
        judge_swapped = {}

        def _charges_set(obj):
            if not isinstance(obj, dict):
                return set()
            raw = obj.get("final_charges") or []
            if not isinstance(raw, list):
                return set()
            out = []
            for x in raw:
                if isinstance(x, dict):
                    out.append(
                        x.get("charge") or x.get("article") or x.get("name") or str(x)
                    )
                else:
                    out.append(str(x) if x is not None else "")
            return set(out)

        if args.mode in ("full", "agents_no_rag") and "error" not in judge_out:
            judge_swapped = judge_agent.run(
                fact_text, defense_out, prosecutor_out, contexts["judge"][0], contexts["judge"][1]
            )
            c1 = _charges_set(judge_out)
            c2 = _charges_set(judge_swapped)
            consistency_flag = c1 != c2

        # Write result incrementally
        entry = {
            "case_id":              case_id,
            "mode":                 args.mode,
            "split":                args.split,
            "facts":                fact_text,
            "ground_truth_labels":  labels,
            "ground_truth_articles": gt_articles,
            "ground_truth_charges": gt_articles,
            "retrieved_statutes":   [c for c in contexts["retrieved_merged"] if c.get("source")=="statute"],
            "retrieved_precedents": [c for c in contexts["retrieved_merged"] if c.get("source")=="precedent"],
            "retrieved_prosecution": contexts["retrieved_prosecution"],
            "retrieved_defense": contexts["retrieved_defense"],
            "prosecutor":           prosecutor_out,
            "defense":              defense_out,
            "judge":                judge_out,
            "judge_swapped":        judge_swapped,
            "consistency_flag":     consistency_flag,
            "llm_used":             llm_name
        }
        with open(out_path, 'a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        if (i + 1) % 50 == 0:
            logger.info(f"Progress: {i+1}/{len(cases)}")

    logger.info(f"Done. Results in {out_path}")

if __name__ == "__main__":
    main()