"""Single Ordered Audit Writer for EAIC.

Reads zero-PII telemetry events from dedicated Redis Streams (AOF + noeviction),
computes the SHA-256 hash chain, inserts into PostgreSQL using the INSERT-only
eaic_audit_writer role, and persists the latest (seq, record_hash) to an external
head-hash anchor file so even deletion of the final ledger row is detectable.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import redis

from canonical import GENESIS_HASH, compute_record_hash, format_utc_timestamp

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "eaic")
POSTGRES_USER = os.getenv("POSTGRES_USER", "eaic_audit_writer")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "eaic_audit_writer_dev_pw")

REDIS_AUDIT_URL = os.getenv("REDIS_AUDIT_URL", "redis://redis-audit:6379/0")
STREAM_KEY = os.getenv("AUDIT_STREAM_KEY", "eaic:audit:stream")
CONSUMER_GROUP = os.getenv("AUDIT_CONSUMER_GROUP", "eaic_audit_writers")
CONSUMER_NAME = os.getenv("AUDIT_CONSUMER_NAME", "single-writer-1")
HEAD_HASH_FILE = Path(os.getenv("HEAD_HASH_FILE", "/var/lib/eaic/head_hash.json"))


def get_pg_conn() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        autocommit=False,
    )


def ensure_consumer_group(r: redis.Redis) -> None:
    try:
        r.xgroup_create(STREAM_KEY, CONSUMER_GROUP, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def load_last_hash(conn: psycopg.Connection) -> tuple[int, str]:
    with conn.cursor() as cur:
        cur.execute("SELECT seq, record_hash FROM audit_ledger ORDER BY seq DESC LIMIT 1;")
        row = cur.fetchone()
    if row is None:
        return 0, GENESIS_HASH
    return int(row[0]), str(row[1])


def persist_head_anchor(seq: int, record_hash: str) -> None:
    HEAD_HASH_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = HEAD_HASH_FILE.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps({"last_seq": seq, "head_hash": record_hash}, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(HEAD_HASH_FILE)


def parse_event(fields: dict[str, str]) -> dict:
    created_at = fields.get("created_at") or format_utc_timestamp(datetime.now(timezone.utc))
    return {
        "trace_id": fields["trace_id"],
        "tenant_id": fields["tenant_id"],
        "contract_id": fields["contract_id"],
        "path": fields["path"],
        "task_type": fields.get("task_type", "unknown"),
        "tier_used": fields.get("tier_used", "none"),
        "cache_status": fields.get("cache_status", "not_applicable"),
        "engine_name": fields.get("engine_name", "none"),
        "cold_start": fields.get("cold_start", "false").lower() == "true",
        "prompt_tokens": int(fields.get("prompt_tokens", "0")),
        "completion_tokens": int(fields.get("completion_tokens", "0")),
        "latency_ms": float(fields.get("latency_ms", "0.0")),
        "energy_estimate_joules": float(fields.get("energy_estimate_joules", "0.0")),
        "energy_method": fields.get("energy_method", "proxy"),
        "created_at": format_utc_timestamp(created_at),
    }


def process_message(
    r: redis.Redis,
    conn: psycopg.Connection,
    msg_id: str,
    fields: dict[str, str],
    last_seq: int,
    prev_hash: str,
) -> tuple[int, str]:
    record = parse_event(fields)
    record_hash = compute_record_hash(prev_hash, record)

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO audit_ledger (
                trace_id, tenant_id, contract_id, path, task_type,
                tier_used, cache_status, engine_name, cold_start,
                prompt_tokens, completion_tokens, latency_ms,
                energy_estimate_joules, energy_method, created_at,
                prev_hash, record_hash
            ) VALUES (
                %(trace_id)s, %(tenant_id)s, %(contract_id)s, %(path)s, %(task_type)s,
                %(tier_used)s, %(cache_status)s, %(engine_name)s, %(cold_start)s,
                %(prompt_tokens)s, %(completion_tokens)s, %(latency_ms)s,
                %(energy_estimate_joules)s, %(energy_method)s, %(created_at)s,
                %(prev_hash)s, %(record_hash)s
            )
            ON CONFLICT (trace_id) DO NOTHING
            RETURNING seq;
            """,
            {**record, "prev_hash": prev_hash, "record_hash": record_hash},
        )
        row = cur.fetchone()

    conn.commit()
    r.xack(STREAM_KEY, CONSUMER_GROUP, msg_id)

    if row is None:
        # Already committed before a previous crash/redelivery: acked idempotently without advancing hash
        print(f"[audit-worker] duplicate trace={record['trace_id']} already committed; XACKed idempotently")
        return last_seq, prev_hash

    new_seq = int(row[0])
    persist_head_anchor(new_seq, record_hash)
    print(f"[audit-worker] committed seq={new_seq} trace={record['trace_id']} hash={record_hash[:12]}...")
    return new_seq, record_hash


def drain_pending(r: redis.Redis, conn: psycopg.Connection, last_seq: int, prev_hash: str) -> tuple[int, str]:
    """Reclaim and process any pending messages stuck in PEL after a restart via XAUTOCLAIM."""
    next_start = "0-0"
    while True:
        next_start, claimed, _deleted = r.xautoclaim(
            name=STREAM_KEY,
            groupname=CONSUMER_GROUP,
            consumername=CONSUMER_NAME,
            min_idle_time=0,
            start_id=next_start,
            count=32,
        )
        if not claimed:
            break
        for msg_id, fields in claimed:
            last_seq, prev_hash = process_message(r, conn, msg_id, fields, last_seq, prev_hash)
        if next_start == "0-0":
            break
    return last_seq, prev_hash


def main() -> None:
    r = redis.from_url(REDIS_AUDIT_URL, decode_responses=True)
    ensure_consumer_group(r)
    conn = get_pg_conn()
    last_seq, prev_hash = load_last_hash(conn)
    print(f"[audit-worker] started; last_seq={last_seq}, head_hash={prev_hash[:12]}...")

    # Reclaim any un-ACKed messages from a prior crash before reading new ones
    last_seq, prev_hash = drain_pending(r, conn, last_seq, prev_hash)

    while True:
        try:
            entries = r.xreadgroup(
                groupname=CONSUMER_GROUP,
                consumername=CONSUMER_NAME,
                streams={STREAM_KEY: ">"},
                count=32,
                block=2000,
            )
            if not entries:
                continue

            for _stream, messages in entries:
                for msg_id, fields in messages:
                    last_seq, prev_hash = process_message(r, conn, msg_id, fields, last_seq, prev_hash)

        except Exception as exc:
            print(f"[audit-worker] error: {exc}; retrying in 2s...")
            try:
                conn.rollback()
            except Exception:
                conn = get_pg_conn()
            time.sleep(2)


if __name__ == "__main__":
    main()
