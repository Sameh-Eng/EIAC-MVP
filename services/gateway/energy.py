"""Egyptian Electricity Pricing & Energy-to-Cost Converter for EAIC (Project P4).

Default tariff is grounded in Egypt's August 2026 electricity tariff schedule
(Tier 7, > 1,000 kWh/month flat bracket):
- 2.89 EGP / kWh
- Configurable PUE (Power Usage Effectiveness, default 1.5 for on-premises server room)
- Configurable EGP/USD exchange rate (default 54.15 EGP per USD)

All parameters are overrideable via environment variables in .env / docker-compose.yml.
"""

from __future__ import annotations

import os

JOULES_PER_KWH = 3_600_000.0


def get_pricing_config() -> dict:
    egp_per_kwh = float(os.getenv("EGYPT_ELECTRICITY_EGP_PER_KWH", "2.89"))
    egp_per_usd = float(os.getenv("EGP_PER_USD", "54.15"))
    pue = float(os.getenv("DATACENTER_PUE", "1.5"))
    tariff_label = os.getenv("EGYPT_TARIFF_LABEL", "Egypt Tier 7 (>1,000 kWh, Aug 2026)")
    usd_per_kwh = egp_per_kwh / egp_per_usd if egp_per_usd > 0 else 0.0
    return {
        "tariff_label": tariff_label,
        "egp_per_kwh": round(egp_per_kwh, 4),
        "egp_per_usd": round(egp_per_usd, 4),
        "usd_per_kwh": round(usd_per_kwh, 6),
        "pue": round(pue, 3),
    }


def joules_to_egypt_cost(joules: float, cfg: dict | None = None) -> dict:
    """Convert IT-level GPU Joules into facility kWh, EGP, and USD using Egyptian tariff."""
    c = cfg or get_pricing_config()
    safe_j = max(0.0, float(joules))
    kwh_it = safe_j / JOULES_PER_KWH
    kwh_facility = kwh_it * c["pue"]
    cost_egp = kwh_facility * c["egp_per_kwh"]
    cost_usd = cost_egp / c["egp_per_usd"] if c["egp_per_usd"] > 0 else 0.0
    return {
        "joules": round(safe_j, 4),
        "kwh_it": round(kwh_it, 8),
        "kwh_facility": round(kwh_facility, 8),
        "egp": round(cost_egp, 6),
        "usd": round(cost_usd, 6),
    }


def project_savings_for_volume(
    *,
    avg_llm_joules: float,
    hit_rate_pct: float,
    query_volume: int = 1_000_000,
    cfg: dict | None = None,
) -> dict:
    """Project electricity savings at scale (e.g., 1M queries) from observed hit rate & LLM energy."""
    c = cfg or get_pricing_config()
    projected_hits = query_volume * max(0.0, min(100.0, float(hit_rate_pct))) / 100.0
    projected_joules = projected_hits * max(0.0, float(avg_llm_joules))
    conv = joules_to_egypt_cost(projected_joules, c)
    return {
        "query_volume": query_volume,
        "projected_hits": int(round(projected_hits)),
        "kwh_facility": round(conv["kwh_facility"], 3),
        "egp": round(conv["egp"], 2),
        "usd": round(conv["usd"], 2),
    }
