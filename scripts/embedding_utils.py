"""
Shared embedding loader for dense retrieval.

Supports:
- sentence_transformer: SentenceTransformer models (BGE-M3, etc.)
- hf: HuggingFace encoder (e.g. LawFormer) via mean-pool + normalize;
      model must expose last_hidden_state and accept input_ids/attention_mask.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Union

import numpy as np

logger = logging.getLogger(__name__)

EncoderType = str  # "sentence_transformer" | "hf"


def load_embedding_model(
    model_path: str,
    device: str,
    encoder_type: str = "sentence_transformer",
):
    """Load encoder for dense retrieval. Returns an object with .encode() and .max_seq_length."""
    if "cuda" in device:
        import torch
        assert torch.cuda.is_available(), "[FATAL] CUDA not available. Embedding requires GPU."
    if encoder_type == "hf":
        return _load_hf_encoder(model_path, device)
    return _load_sentence_transformer(model_path, device)


def _load_sentence_transformer(model_path: str, device: str):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, device=device)
    model.eval()
    return model


def _load_hf_encoder(model_path: str, device: str):
    """Load HuggingFace encoder (e.g. LawFormer) and wrap for .encode(texts, ...)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model = model.to(device)
    model.eval()

    wrapper = _HFEncoderWrapper(model=model, tokenizer=tokenizer, device=device)
    return wrapper


class _HFEncoderWrapper:
    """Wraps a HuggingFace encoder to match SentenceTransformer-like .encode() interface."""

    def __init__(self, model, tokenizer, device: str):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_seq_length = 512  # caller can set 1024, 2048, 4096

    def encode(
        self,
        sentences: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        **kwargs: Any,
    ):
        """Encode texts to embeddings. Mean-pool over token representations, then optional L2 norm."""
        if isinstance(sentences, str):
            sentences = [sentences]
        import torch
        all_embs = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                out = self.model(**encoded)
            # last_hidden_state: (batch, seq_len, dim)
            hidden = out.last_hidden_state
            mask = encoded.get("attention_mask")
            if mask is not None:
                # masked mean
                mask = mask.unsqueeze(-1).float()
                hidden = hidden * mask
                lengths = mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
                emb = (hidden.sum(dim=1) / lengths).float()
            else:
                emb = hidden.mean(dim=1).float()
            if normalize_embeddings:
                norms = torch.norm(emb, dim=1, keepdim=True)
                norms = norms.clamp(min=1e-9)
                emb = emb / norms
            if convert_to_numpy:
                emb = emb.cpu().numpy()
            all_embs.append(emb)
        out_emb = np.vstack(all_embs).astype(np.float32)
        if normalize_embeddings and convert_to_numpy:
            n = np.linalg.norm(out_emb, axis=1, keepdims=True)
            n[n == 0] = 1.0
            out_emb = out_emb / n
        return out_emb
