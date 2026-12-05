"""OpenAI-Compatible Three-Tier Cascade Client for EAIC (Project P4) MVP.

Works identically against Ollama/llama.cpp (MVP laptop) and vLLM (Grad II GPU server).
- free_text routes directly to Tier 3 (skips Tiers 1 & 2).
- Classification/extraction tasks run Tier 1 -> Tier 2 -> Tier 3 gated by first-token
  logprob confidence >= CASCADE_CONFIDENCE_GAMMA (skipping duplicate model tags when
  multiple tiers map to the same checkpoint on an 8 GB laptop).
- Tracks cold_start per model tag and estimates per-request energy in Joules (proxy).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import httpx


@dataclass
class CascadeResult:
    response_text: str
    tier_used: str
    model_used: str
    confidence: float
    cold_start: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    energy_estimate_joules: float
    response_valid: bool


class CascadeClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "ollama")
        self.tier1_model = os.getenv("TIER1_MODEL", "llama3.1:8b")
        self.tier2_model = os.getenv("TIER2_MODEL", "llama3.1:8b")
        self.tier3_model = os.getenv("TIER3_MODEL", "llama3.1:8b")
        self.gamma = float(os.getenv("CASCADE_CONFIDENCE_GAMMA", "0.80"))
        self.watts = {
            "tier1": float(os.getenv("GPU_WATTS_PROXY_TIER1", "35.0")),
            "tier2": float(os.getenv("GPU_WATTS_PROXY_TIER2", "75.0")),
            "tier3": float(os.getenv("GPU_WATTS_PROXY_TIER3", "105.0")),
        }
        self._warm_models: set[str] = set()

    def _call_tier(self, tier_name: str, model_name: str, prompt: str, task_type: str) -> CascadeResult:
        is_cold = model_name not in self._warm_models
        system_prompt = (
            "أنت مساعد ذكي للخدمات الحكومية والتنظيمية في مصر. أجب بدقة واختصار باللغة العربية."
            if task_type == "free_text"
            else "أنت مصنف طلبات تنظيمية مصرية. أجب بوضوح واختصار مع مراعاة النفي والموافقة بدقة."
        )
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 128 if task_type == "free_text" else 48,
            "logprobs": True,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=180.0,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            data = resp.json()
            self._warm_models.add(model_name)

            choice = data["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            usage = data.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))

            # Confidence from first generated token logprob (if returned by runner)
            confidence = 1.0
            logprobs_obj = choice.get("logprobs")
            if logprobs_obj and isinstance(logprobs_obj.get("content"), list) and logprobs_obj["content"]:
                first_lp = logprobs_obj["content"][0].get("logprob")
                if first_lp is not None:
                    confidence = float(math.exp(float(first_lp)))

            joules = self.watts.get(tier_name, 75.0) * (elapsed_ms / 1000.0)
            return CascadeResult(
                response_text=text,
                tier_used=tier_name,
                model_used=model_name,
                confidence=round(confidence, 4),
                cold_start=is_cold,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=round(elapsed_ms, 2),
                energy_estimate_joules=round(joules, 4),
                response_valid=len(text) > 0,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CascadeResult(
                response_text=f"[cascade_error: {exc}]",
                tier_used=f"{tier_name}_error",
                model_used=model_name,
                confidence=0.0,
                cold_start=is_cold,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=round(elapsed_ms, 2),
                energy_estimate_joules=0.0,
                response_valid=False,
            )

    def infer(self, prompt: str, task_type: str) -> CascadeResult:
        # Free-text always bypasses Tiers 1 & 2 and goes directly to Tier 3
        if task_type == "free_text":
            return self._call_tier("tier3", self.tier3_model, prompt, task_type)

        tiers = [("tier1", self.tier1_model)]
        if self.tier2_model != self.tier1_model:
            tiers.append(("tier2", self.tier2_model))
        if self.tier3_model not in (self.tier1_model, self.tier2_model):
            tiers.append(("tier3", self.tier3_model))

        total_latency = 0.0
        total_joules = 0.0
        any_cold = False
        last_res: CascadeResult | None = None

        for idx, (tier_name, model_name) in enumerate(tiers):
            res = self._call_tier(tier_name, model_name, prompt, task_type)
            total_latency += res.latency_ms
            total_joules += res.energy_estimate_joules
            any_cold = any_cold or res.cold_start
            last_res = res

            is_last_tier = idx == len(tiers) - 1
            if res.response_valid and (res.confidence >= self.gamma or is_last_tier):
                res.latency_ms = round(total_latency, 2)
                res.energy_estimate_joules = round(total_joules, 4)
                res.cold_start = any_cold
                return res

        assert last_res is not None
        last_res.latency_ms = round(total_latency, 2)
        last_res.energy_estimate_joules = round(total_joules, 4)
        last_res.cold_start = any_cold
        return last_res
