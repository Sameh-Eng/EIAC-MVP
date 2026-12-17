"""OpenAI-Compatible Three-Tier Cascade Client for EAIC (Project P4).

Works identically against Ollama/llama.cpp (MVP laptop) and vLLM (Grad II GPU server).
- free_text routes directly to Tier 3 (route='direct_large', skips Tiers 1 & 2).
- Structured tasks run Tier 1 -> Tier 2 -> Tier 3 gated by Gatekeeper temperature-scaled
  confidence >= gamma_1 / gamma_2 (skipping duplicate model tags when multiple tiers share
  a checkpoint on an 8 GB laptop).
- Fail-safe missing-logprob handling: never fakes confidence=1.0 when logprobs are absent;
  follows CASCADE_MISSING_LOGPROBS_POLICY ('escalate' by default).
- Tracks tiers_tried, route, error_code (INFERENCE_VALIDATION_FAILED), cold_start, and
  Egyptian electricity cost (EGP & USD) alongside Joules (proxy).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

from energy import joules_to_egypt_cost


@dataclass
class CascadeResult:
    response_text: str
    tier_used: str
    model_used: str
    confidence: float
    confidence_source: str
    logprobs_available: bool
    route: str
    tiers_tried: list[str] = field(default_factory=list)
    cold_start: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    energy_estimate_joules: float = 0.0
    energy_cost_egp: float = 0.0
    energy_cost_usd: float = 0.0
    response_valid: bool = False
    error_code: Optional[str] = None
    error_detail: Optional[str] = None


def calibrate_first_token_confidence(
    logprobs_obj: Optional[dict], temperature: float = 1.0
) -> tuple[float, bool, str]:
    """Compute Gatekeeper temperature-scaled confidence from OpenAI-style logprobs.

    Returns (calibrated_confidence, logprobs_available, confidence_source).
    Never invents 1.0 when logprobs are missing.
    """
    t = max(0.05, float(temperature))
    if not logprobs_obj or not isinstance(logprobs_obj.get("content"), list) or not logprobs_obj["content"]:
        return 0.0, False, "missing_logprobs"

    first_tok = logprobs_obj["content"][0]
    top_lps = first_tok.get("top_logprobs")
    if isinstance(top_lps, list) and len(top_lps) >= 2:
        lps = [float(item["logprob"]) for item in top_lps if item.get("logprob") is not None]
        if lps:
            scaled = [lp / t for lp in lps]
            max_s = max(scaled)
            exps = [math.exp(s - max_s) for s in scaled]
            denom = sum(exps)
            if denom > 0:
                return round(max(exps) / denom, 4), True, "calibrated_top_logprobs"

    first_lp = first_tok.get("logprob")
    if first_lp is not None:
        # Power-scaled probability approximation when only selected token logprob is returned
        p_cal = math.exp(min(0.0, float(first_lp)) / t)
        return round(max(0.0, min(1.0, p_cal)), 4), True, "calibrated_logprob"

    return 0.0, False, "missing_logprobs"


class CascadeClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "ollama")
        self.tier1_model = os.getenv("TIER1_MODEL", "qwen2.5:1.5b-instruct")
        self.tier2_model = os.getenv("TIER2_MODEL", "llama3.1:8b")
        self.tier3_model = os.getenv("TIER3_MODEL", "llama3.1:8b")
        default_gamma = float(os.getenv("CASCADE_CONFIDENCE_GAMMA", "0.80"))
        self.gamma_tier1 = float(os.getenv("CASCADE_GAMMA_TIER1", str(default_gamma)))
        self.gamma_tier2 = float(os.getenv("CASCADE_GAMMA_TIER2", str(max(default_gamma, 0.85))))
        self.temperature = float(os.getenv("CASCADE_TEMPERATURE", "1.0"))
        self.missing_logprobs_policy = os.getenv("CASCADE_MISSING_LOGPROBS_POLICY", "escalate").lower()
        self.watts = {
            "tier1": float(os.getenv("GPU_WATTS_PROXY_TIER1", "35.0")),
            "tier2": float(os.getenv("GPU_WATTS_PROXY_TIER2", "75.0")),
            "tier3": float(os.getenv("GPU_WATTS_PROXY_TIER3", "105.0")),
        }
        self._warm_models: set[str] = set()

    def _threshold_for_tier(self, tier_name: str) -> float:
        return self.gamma_tier1 if tier_name == "tier1" else self.gamma_tier2

    def _validate_response(self, text: str) -> bool:
        cleaned = text.strip()
        if not cleaned or cleaned.startswith("[cascade_error:"):
            return False
        return True

    def _call_tier(self, tier_name: str, model_name: str, prompt: str, task_type: str, route: str) -> CascadeResult:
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
            "top_logprobs": 5,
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

            confidence, lp_avail, conf_src = calibrate_first_token_confidence(
                choice.get("logprobs"), temperature=self.temperature
            )
            joules = self.watts.get(tier_name, 75.0) * (elapsed_ms / 1000.0)
            cost = joules_to_egypt_cost(joules)
            valid = self._validate_response(text)

            return CascadeResult(
                response_text=text,
                tier_used=tier_name,
                model_used=model_name,
                confidence=confidence,
                confidence_source=conf_src,
                logprobs_available=lp_avail,
                route=route,
                tiers_tried=[tier_name],
                cold_start=is_cold,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=round(elapsed_ms, 2),
                energy_estimate_joules=round(joules, 4),
                energy_cost_egp=cost["egp"],
                energy_cost_usd=cost["usd"],
                response_valid=valid,
                error_code=None if valid else "INFERENCE_VALIDATION_FAILED",
                error_detail=None if valid else "Model returned empty or invalid output",
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CascadeResult(
                response_text="",
                tier_used=f"{tier_name}_error",
                model_used=model_name,
                confidence=0.0,
                confidence_source="error",
                logprobs_available=False,
                route=route,
                tiers_tried=[tier_name],
                cold_start=is_cold,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=round(elapsed_ms, 2),
                energy_estimate_joules=0.0,
                energy_cost_egp=0.0,
                energy_cost_usd=0.0,
                response_valid=False,
                error_code="INFERENCE_VALIDATION_FAILED",
                error_detail=str(exc),
            )

    def _should_accept(self, res: CascadeResult, tier_name: str, is_last_tier: bool) -> bool:
        if not res.response_valid:
            return False
        if is_last_tier:
            return True
        if not res.logprobs_available:
            return self.missing_logprobs_policy == "accept"
        return res.confidence >= self._threshold_for_tier(tier_name)

    def infer(self, prompt: str, task_type: str) -> CascadeResult:
        # Free-text always bypasses Tiers 1 & 2 and goes directly to Tier 3
        if task_type == "free_text":
            return self._call_tier("tier3", self.tier3_model, prompt, task_type, route="direct_large")

        tiers = [("tier1", self.tier1_model)]
        if self.tier2_model != self.tier1_model:
            tiers.append(("tier2", self.tier2_model))
        if self.tier3_model not in (self.tier1_model, self.tier2_model):
            tiers.append(("tier3", self.tier3_model))

        total_latency = 0.0
        total_joules = 0.0
        any_cold = False
        tried: list[str] = []
        last_res: CascadeResult | None = None

        for idx, (tier_name, model_name) in enumerate(tiers):
            res = self._call_tier(tier_name, model_name, prompt, task_type, route="cascade")
            tried.append(tier_name)
            total_latency += res.latency_ms
            total_joules += res.energy_estimate_joules
            any_cold = any_cold or res.cold_start
            last_res = res

            is_last_tier = idx == len(tiers) - 1
            if self._should_accept(res, tier_name, is_last_tier):
                cost = joules_to_egypt_cost(total_joules)
                res.tiers_tried = tried
                res.latency_ms = round(total_latency, 2)
                res.energy_estimate_joules = round(total_joules, 4)
                res.energy_cost_egp = cost["egp"]
                res.energy_cost_usd = cost["usd"]
                res.cold_start = any_cold
                return res

        assert last_res is not None
        cost = joules_to_egypt_cost(total_joules)
        last_res.tiers_tried = tried
        last_res.latency_ms = round(total_latency, 2)
        last_res.energy_estimate_joules = round(total_joules, 4)
        last_res.energy_cost_egp = cost["egp"]
        last_res.energy_cost_usd = cost["usd"]
        last_res.cold_start = any_cold
        if not last_res.error_code:
            last_res.error_code = "INFERENCE_VALIDATION_FAILED"
        return last_res
