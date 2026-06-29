"""LangChain-compatible wrapper for local DeepSeek model."""
import re
import os
import torch
from typing import Optional, List, Any
from langchain_core.language_models.llms import LLM
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM


class DeepSeekLLM(LLM):
    model_path: str
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.1
    _tokenizer: Any = None
    _model: Any = None

    class Config:
        arbitrary_types_allowed = True

    def load(self):
        """Load model and tokenizer. Call once before use."""
        if self._model is not None:
            return
        import json as _json
        adapter_cfg_path = os.path.join(self.model_path, "adapter_config.json")
        if os.path.exists(adapter_cfg_path):
            from peft import PeftModel
            from transformers import BitsAndBytesConfig
            adapter_cfg = _json.load(open(adapter_cfg_path))
            base_path = adapter_cfg["base_model_name_or_path"]
            self._tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base = AutoModelForCausalLM.from_pretrained(
                base_path,
                quantization_config=bnb,
                device_map="auto",
                trust_remote_code=True,
            )
            self._model = PeftModel.from_pretrained(base, self.model_path, is_trainable=False)
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )
            total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            if total_vram < 20 or "14B" in os.path.basename(self.model_path):
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    quantization_config=bnb,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    dtype=torch.bfloat16,
                    device_map="auto",
                    trust_remote_code=True,
                )
        self._model.eval()

    @property
    def _llm_type(self) -> str:
        return "deepseek_local"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> str:
        self.load()
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = self._model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        raw = self._tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        raw = re.sub(r"<think>.*$", "", raw, flags=re.DOTALL)
        raw = re.sub(r"^.*?</think>", "", raw, flags=re.DOTALL)
        return raw.strip()
