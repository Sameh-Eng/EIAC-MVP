"""EAIC Path B Shared NLP Service (/embed and /nli/batch).

Runs CPU-only (thread-capped to avoid contention with Ollama on i9-14900HX) using pure
PyTorch + transformers (no scipy/sklearn). Plain FIFO queue first; DRR scheduler will be
layered on after MasriCache is verified end-to-end.
"""

from __future__ import annotations

import os
import time
from typing import Literal

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "6")))

E5_MODEL_NAME = os.getenv("E5_MODEL_NAME", "intfloat/multilingual-e5-small")
NLI_MODEL_NAME = os.getenv("NLI_MODEL_NAME", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
EMBEDDING_PREFIX = os.getenv("EMBEDDING_PREFIX", "query: ")
EMBED_MAX_LENGTH = int(os.getenv("EMBED_MAX_LENGTH", "256"))
NLI_MAX_LENGTH = int(os.getenv("NLI_MAX_LENGTH", "256"))

app = FastAPI(title="EAIC Shared NLP Service (Path B)", version="0.2.0")

# Loaded once at startup so requests never incur model load latency
_e5_tok = None
_e5_model = None
_nli_tok = None
_nli_model = None
_nli_quantization = "fp32"
_entail_idx = 0
_contrad_idx = 2


@app.on_event("startup")
def load_models() -> None:
    global _e5_tok, _e5_model, _nli_tok, _nli_model, _nli_quantization, _entail_idx, _contrad_idx
    t0 = time.perf_counter()
    _e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    _e5_model = AutoModel.from_pretrained(E5_MODEL_NAME)
    _e5_model.eval()

    _nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
    _nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
    _nli_model.eval()

    # Optional CPU dynamic INT8 quantization for faster laptop demo NLI (set NLI_QUANTIZE_INT8=0 to disable)
    if os.getenv("NLI_QUANTIZE_INT8", "1") == "1":
        try:
            _nli_model = torch.ao.quantization.quantize_dynamic(
                _nli_model, {torch.nn.Linear}, dtype=torch.qint8
            )
            _nli_quantization = "int8_dynamic"
            print("[nlp-service] applied CPU dynamic INT8 quantization to NLI model")
        except Exception as exc:
            _nli_quantization = "fp32"
            print(f"[nlp-service] INT8 quantization skipped: {exc}")

    label2id = {k.lower(): v for k, v in _nli_model.config.label2id.items()}
    _entail_idx = label2id.get("entailment", 0)
    _contrad_idx = label2id.get("contradiction", 2)
    print(f"[nlp-service] models loaded in {(time.perf_counter() - t0):.2f}s (threads={torch.get_num_threads()})")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    apply_prefix: bool = True


class NliPair(BaseModel):
    premise: str
    hypothesis: str


class NliBatchRequest(BaseModel):
    pairs: list[NliPair] = Field(..., min_length=1)
    caller: Literal["c09", "cache_validation"] = "cache_validation"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "e5_model": E5_MODEL_NAME,
        "nli_model": NLI_MODEL_NAME,
        "torch_threads": torch.get_num_threads(),
        "offline": os.getenv("HF_HUB_OFFLINE", "0") == "1",
    }


@app.post("/embed")
def embed(req: EmbedRequest) -> dict:
    t0 = time.perf_counter()
    inputs = [f"{EMBEDDING_PREFIX}{t}" if req.apply_prefix else t for t in req.texts]
    batch = _e5_tok(inputs, padding=True, truncation=True, max_length=EMBED_MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        outputs = _e5_model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        normed = F.normalize(pooled, p=2, dim=1).cpu().tolist()
    return {
        "embeddings": normed,
        "dim": len(normed[0]),
        "execution_profile": {
            "model_id": E5_MODEL_NAME,
            "quantization": "fp32",
            "normalized": True,
            "max_input_tokens": EMBED_MAX_LENGTH,
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@app.post("/nli/batch")
def nli_batch(req: NliBatchRequest) -> dict:
    t0 = time.perf_counter()
    premises = [p.premise for p in req.pairs]
    hypotheses = [p.hypothesis for p in req.pairs]
    batch = _nli_tok(premises, hypotheses, padding=True, truncation=True, max_length=NLI_MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        logits = _nli_model(**batch).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    results = [
        {
            "entailment": round(float(p[_entail_idx]), 4),
            "contradiction": round(float(p[_contrad_idx]), 4),
            "neutral": round(float(1.0 - p[_entail_idx] - p[_contrad_idx]), 4),
        }
        for p in probs
    ]
    return {
        "results": results,
        "caller": req.caller,
        "execution_profile": {
            "model_id": NLI_MODEL_NAME,
            "quantization": _nli_quantization,
            "max_input_tokens": NLI_MAX_LENGTH,
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
