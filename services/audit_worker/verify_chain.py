"""Tamper-evidence verifier for EAIC audit_ledger.

Verifies:
1. Strict monotonic contiguous seq ordering (detects middle-row deletion).
2. prev_hash linkage from GENESIS_HASH across every row.
3. Recomputed SHA-256 record_hash using pinned canonical JSON serialization.
4. External head_hash anchor comparison (detects deletion of the final row,
   which an internal-only hash chain cannot detect on its own).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import psycopg

from canonical import GENESIS_HASH, compute_record_hash

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "eaic")
POSTGRES_USER = os.getenv("POSTGRES_USER", "eaic_audit_writer")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "eaic_audit_writer_dev_pw")
HEAD_HASH_FILE = Path(os.getenv("HEAD_HASH_FILE", "/var/lib/eaic/head_hash.json"))


def verify() -> int:
    conn = psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT seq, trace_id, tenant_id, contract_id, path, task_type,
                   tier_used, cache_status, engine_name, cold_start,
                   prompt_tokens, completion_tokens, latency_ms,
                   energy_estimate_joules, energy_method, created_at,
                   prev_hash, record_hash
            FROM audit_ledger
            ORDER BY seq ASC;
            """
        )
        rows = cur.fetchall()
    conn.close()

    expected_prev = GENESIS_HASH
    expected_seq = 1
    last_seq = 0
    last_hash = GENESIS_HASH

    for row in rows:
        (
            seq, trace_id, tenant_id, contract_id, path, task_type,
            tier_used, cache_status, engine_name, cold_start,
            prompt_tokens, completion_tokens, latency_ms,
            energy_estimate_joules, energy_method, created_at,
            prev_hash, record_hash,
        ) = row

        if seq != expected_seq:
            print(f"[FAIL] Sequence gap detected: expected seq={expected_seq}, got seq={seq}")
            return 1

        if prev_hash != expected_prev:
            print(f"[FAIL] Hash chain broken at seq={seq}: prev_hash mismatch")
            return 1

        record = {
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "contract_id": contract_id,
            "path": path,
            "task_type": task_type,
            "tier_used": tier_used,
            "cache_status": cache_status,
            "engine_name": engine_name,
            "cold_start": cold_start,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": latency_ms,
            "energy_estimate_joules": energy_estimate_joules,
            "energy_method": energy_method,
            "created_at": created_at,
        }
        recomputed = compute_record_hash(prev_hash, record)
        if recomputed != record_hash:
            print(f"[FAIL] Tampering detected at seq={seq} (trace={trace_id}): hash mismatch")
            return 1

        expected_prev = record_hash
        expected_seq += 1
        last_seq = seq
        last_hash = record_hash

    if HEAD_HASH_FILE.exists():
        anchor = json.loads(HEAD_HASH_FILE.read_text(encoding="utf-8"))
        if anchor.get("last_seq") != last_seq or anchor.get("head_hash") != last_hash:
            print(
                f"[FAIL] Tail truncation/tampering detected against external anchor: "
                f"anchor=(seq={anchor.get('last_seq')}, hash={str(anchor.get('head_hash'))[:12]}), "
                f"db=(seq={last_seq}, hash={last_hash[:12]})"
            )
            return 1
        anchor_status = "external head_hash anchor MATCHED"
    else:
        anchor_status = "no external head_hash anchor file found (tail-row deletion not detectable without anchor)"

    print(f"[VALID] Verified {len(rows)} audit_ledger rows (seq 1..{last_seq}); {anchor_status}.")
    return 0


if __name__ == "__main__":
    sys.exit(verify())
