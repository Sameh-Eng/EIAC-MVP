"""Pinned canonical serialization and SHA-256 hash-chain utilities for EAIC audit_ledger.

Both worker.py and verify_chain.py import this module so field order, numeric formatting,
and UTC timestamp formatting are guaranteed identical across write and verification.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

GENESIS_HASH = "0" * 64


def format_utc_timestamp(ts: datetime | str) -> str:
    """Normalize any datetime or ISO string to UTC ISO-8601 with microsecond precision."""
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonicalize_record(record: dict[str, Any]) -> str:
    """Return deterministic JSON with pinned field order and pinned numeric/timestamp formats.

    Never includes raw prompts, PII, or cached response text.
    """
    ordered = {
        "trace_id": str(record["trace_id"]),
        "tenant_id": str(record["tenant_id"]),
        "contract_id": str(record["contract_id"]),
        "path": str(record["path"]),
        "task_type": str(record["task_type"]),
        "tier_used": str(record["tier_used"]),
        "cache_status": str(record["cache_status"]),
        "engine_name": str(record["engine_name"]),
        "cold_start": bool(record["cold_start"]),
        "prompt_tokens": int(record["prompt_tokens"]),
        "completion_tokens": int(record["completion_tokens"]),
        "latency_ms": f"{float(record['latency_ms']):.6f}",
        "energy_estimate_joules": f"{float(record['energy_estimate_joules']):.6f}",
        "energy_method": str(record["energy_method"]),
        "created_at": format_utc_timestamp(record["created_at"]),
    }
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=True, sort_keys=False)


def compute_record_hash(prev_hash: str, record: dict[str, Any]) -> str:
    """Compute SHA-256(prev_hash + '|' + canonical_json)."""
    payload = f"{prev_hash}|{canonicalize_record(record)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
