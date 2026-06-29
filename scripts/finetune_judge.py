#!/usr/bin/env python3
"""
Fine-tune DeepSeek-R1-Distill-Qwen-7B on CAIL criminal train set using QLoRA.
Trains the judge agent to predict cited_articles and final_charges from case facts.

Usage:
    python scripts/finetune_judge.py --config config.yaml
"""
import argparse
import json
import os
import sys
import random
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

assert torch.cuda.is_available(), "[FATAL] CUDA required for fine-tuning."

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from parse_labels import labels_to_article_ids

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

os.makedirs("logs", exist_ok=True)
os.makedirs("models/finetuned_judge", exist_ok=True)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_training_example(case: dict) -> dict:
    fact = case.get("fact", "")[:2000]
    labels = case.get("labels", [])
    article_ids = labels_to_article_ids(labels)
    if not article_ids:
        return None

    # Detect sentencing modifiers from fact text
    modifiers = []
    if any(w in fact for w in ["自首", "如实供述", "自动投案"]):
        modifiers.append("被告人有自首情节，依据刑法第67条从轻处罚")
    if "缓刑" in fact:
        modifiers.append("判处缓刑，依据刑法第72条、第73条")
    if any(w in fact for w in ["罚金", "并处罚金"]):
        modifiers.append("并处罚金，依据刑法第52条、第53条")
    if any(w in fact for w in ["累犯", "前科"]):
        modifiers.append("认定累犯，依据刑法第65条从重处罚")
    if any(w in fact for w in ["共同犯罪", "同案犯", "共谋"]):
        modifiers.append("认定共同犯罪，依据刑法第25条")
    if "从犯" in fact:
        modifiers.append("认定从犯，依据刑法第27条从轻处罚")
    if "未遂" in fact:
        modifiers.append("犯罪未遂，依据刑法第23条从轻处罚")
    if any(w in fact for w in ["没收", "追缴"]):
        modifiers.append("依据刑法第64条追缴财物")
    if any(w in fact for w in ["立功", "检举揭发"]):
        modifiers.append("有立功表现，依据刑法第68条从轻处罚")

    primary = article_ids[0]
    reasoning = f"根据案件事实，被告人的行为符合{primary}的构成要件，依法应当追究刑事责任。"
    if modifiers:
        reasoning += "量刑情节如下：" + "；".join(modifiers) + "。"
    reasoning += "综合全案事实、证据及量刑情节，依法裁判。"

    output_dict = {
        "final_charges": article_ids,
        "cited_articles": article_ids,
        "reasoning": reasoning,
        "confidence": 0.95
    }

    instruction = (
        "你是中国刑事法院法官。根据案件事实作出完整裁判。\n"
        "第一步：确定主要罪名和定罪法条。\n"
        "第二步：识别量刑情节，引用对应法条：\n"
        "- 自首/如实供述 → 刑法第67条\n"
        "- 缓刑 → 刑法第72条、第73条\n"
        "- 罚金 → 刑法第52条、第53条\n"
        "- 累犯 → 刑法第65条\n"
        "- 立功 → 刑法第68条\n"
        "- 财物没收 → 刑法第64条\n"
        "- 共同犯罪 → 刑法第25条\n"
        "- 从犯 → 刑法第27条\n"
        "- 犯罪未遂 → 刑法第23条\n"
        "严格输出JSON，不含任何其他文字。"
    )

    return {
        "instruction": instruction,
        "input": f"案件事实：{fact}",
        "output": json.dumps(output_dict, ensure_ascii=False)
    }

def load_training_data(train_path: str, max_samples: int = None) -> list:
    """Load and convert CAIL train cases to instruction format."""
    # SAFETY CHECK — never train on test data
    assert "test" not in train_path.lower(), \
        f"[FATAL] Attempted to train on test file: {train_path}"

    examples = []
    skipped = 0

    with open(train_path) as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            try:
                case = json.loads(line)
                ex = build_training_example(case)
                if ex:
                    examples.append(ex)
                else:
                    skipped += 1
            except json.JSONDecodeError:
                skipped += 1

    logger.info(f"Loaded {len(examples)} training examples ({skipped} skipped)")
    return examples


def format_prompt(example: dict, tokenizer) -> str:
    """Format instruction+input+output into model's chat template."""
    user_content = f"{example['instruction']}\n\n{example['input']}"
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": example["output"]}
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    return f"User: {user_content}\nAssistant: {example['output']}"


def main():
    # Use only the first 4 balanced GPUs — GPU 4-7 have less memory
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yaml"))
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit training samples. None = use all 81K.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from. None = start from scratch.")
    args = parser.parse_args()

    set_seeds(42)
    cfg = load_config(args.config)

    base_model_path = cfg["models"]["llm_7b_fallback"]
    output_dir = str(REPO_ROOT / "models" / "finetuned_judge")

    logger.info(f"Base model: {base_model_path}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Epochs: {args.epochs} | Batch: {args.batch_size} | GradAccum: {args.grad_accum}")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig
    from torch.utils.data import Dataset

    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Load model with 4-bit quantization (QLoRA) ───────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # ── LoRA config ───────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # ── Dataset ───────────────────────────────────────────────────────────────
    train_path = str(REPO_ROOT / cfg["data"]["cail_train"])
    raw_examples = load_training_data(train_path, max_samples=args.max_samples)

    from datasets import Dataset as HFDataset

    # Build list of dicts first, then convert
    formatted = [{"text": format_prompt(ex, tokenizer)} for ex in raw_examples]
    logger.info(f"Formatted {len(formatted)} examples")
    train_dataset = HFDataset.from_list(formatted)
    logger.info(f"Dataset size: {len(train_dataset)}")
    assert len(train_dataset) > 1000, f"[FATAL] Dataset too small: {len(train_dataset)}"

    # ── Training ──────────────────────────────────────────────────────────────
    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        tf32=True,
        dataloader_num_workers=2,
        report_to="none",
        seed=42,
        dataset_text_field="text",
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    logger.info("Starting fine-tuning...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # ── Save ──────────────────────────────────────────────────────────────────
    logger.info(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Fine-tuning complete.")
    logger.info(f"Update config.yaml llm path to: models/finetuned_judge/")


if __name__ == "__main__":
    main()