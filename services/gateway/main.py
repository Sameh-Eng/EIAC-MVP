"""Thin API Gateway & Capability Router for EAIC (Project P4) MVP.

Implements:
- Tenant API key auth (PostgreSQL) + audit logging on 401 failures
- Path B (Contract C-09): /v1/c09/embed and /v1/c09/nli (Invariant 4: zero cache/cascade)
- Path C (Contract C-11): /v1/c11/infer -> Allowlist (default-deny) -> Input PII screen
  -> MasriCache (3-mode toggle gated by EAIC_DEMO_MODE) -> 3-Tier Cascade -> 5-Point Write Guard
- Non-blocking bounded Redis Streams telemetry emission (zero raw prompts/PII)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import httpx
import psycopg
import redis
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from cascade import CascadeClient
from masricache import MasriCache
from privacy import extract_struct_sig, normalize_arabic, screen_input_pii

app = FastAPI(title="EAIC Gateway MVP (Project P4)", version="0.2.0")

EAIC_DEMO_MODE = os.getenv("EAIC_DEMO_MODE", "true").lower() == "true"
DEFAULT_CACHE_MODE = os.getenv("DEFAULT_CACHE_MODE", "full")
LLM_ENGINE_LABEL = os.getenv("LLM_ENGINE_LABEL", "ollama_gguf")
DEFAULT_ADAPTER_ID = os.getenv("DEFAULT_ADAPTER_ID", "none")
NLP_SERVICE_URL = os.getenv("NLP_SERVICE_URL", "http://nlp-service:8001").rstrip("/")
AUDIT_STREAM_KEY = os.getenv("AUDIT_STREAM_KEY", "eaic:audit:stream")
AUDIT_STREAM_MAXLEN = int(os.getenv("AUDIT_STREAM_MAXLEN", "100000"))

redis_cache = redis.from_url(
    os.getenv("REDIS_CACHE_URL", "redis://redis-cache:6379/0"),
    decode_responses=False,
)
redis_audit = redis.from_url(
    os.getenv("REDIS_AUDIT_URL", "redis://redis-audit:6379/0"),
    decode_responses=True,
    socket_timeout=0.5,
    socket_connect_timeout=0.5,
)

cache_engine = MasriCache(
    redis_cache,
    NLP_SERVICE_URL,
    embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
    cosine_sim_threshold=float(os.getenv("COSINE_SIM_THRESHOLD", "0.94")),
    nli_entailment_threshold=float(os.getenv("NLI_ENTAILMENT_THRESHOLD", "0.80")),
    nli_top_k=int(os.getenv("NLI_TOP_K", "3")),
    t_nli_ms=float(os.getenv("T_NLI_MS", "3000")),
    t_cache_ms=float(os.getenv("T_CACHE_MS", "3500")),
    ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
)
cascade_client = CascadeClient()


@app.on_event("startup")
def startup() -> None:
    cache_engine.ensure_index()
    print("[gateway] Redis 8+ HNSW index ensured; ready.")


def get_pg_conn() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "eaic"),
        user=os.getenv("POSTGRES_USER", "eaic_admin"),
        password=os.getenv("POSTGRES_PASSWORD", "eaic_admin_dev_pw"),
    )


def emit_audit_event(
    *,
    trace_id: str,
    tenant_id: str,
    contract_id: str,
    path: str,
    task_type: str,
    tier_used: str,
    cache_status: str,
    engine_name: str,
    cold_start: bool,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    energy_estimate_joules: float,
) -> None:
    """Best-effort, non-blocking zero-PII telemetry emission with bounded stream length."""
    try:
        redis_audit.xadd(
            AUDIT_STREAM_KEY,
            {
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "contract_id": contract_id,
                "path": path,
                "task_type": task_type,
                "tier_used": tier_used,
                "cache_status": cache_status,
                "engine_name": engine_name,
                "cold_start": "true" if cold_start else "false",
                "prompt_tokens": str(prompt_tokens),
                "completion_tokens": str(completion_tokens),
                "latency_ms": f"{latency_ms:.6f}",
                "energy_estimate_joules": f"{energy_estimate_joules:.6f}",
                "energy_method": "proxy",
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            },
            maxlen=AUDIT_STREAM_MAXLEN,
            approximate=True,
        )
    except Exception as exc:
        print(f"[gateway] telemetry emit warning (trace={trace_id}): {exc}")


def authenticate_tenant(
    x_api_key: str = Header(..., alias="X-API-Key"),
    x_trace_id: Optional[str] = Header(default=None, alias="X-Trace-ID"),
) -> dict:
    key_hash = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
    with get_pg_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT tenant_id, tenant_name, egress_allowed, is_active FROM tenants WHERE api_key_hash = %s;",
            (key_hash,),
        )
        row = cur.fetchone()
    if row is None or not row[3]:
        emit_audit_event(
            trace_id=x_trace_id or str(uuid.uuid4()),
            tenant_id="unknown",
            contract_id="C-11",
            path="C",
            task_type="auth",
            tier_used="none",
            cache_status="auth_rejected",
            engine_name="none",
            cold_start=False,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0.0,
            energy_estimate_joules=0.0,
        )
        raise HTTPException(status_code=401, detail="Invalid or inactive tenant API key")
    return {"tenant_id": row[0], "tenant_name": row[1], "egress_allowed": row[2]}


def is_task_allowlisted(tenant_id: str, task_type: str) -> bool:
    with get_pg_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT is_allowed FROM cache_allowlist WHERE tenant_id = %s AND task_type = %s;",
            (tenant_id, task_type),
        )
        row = cur.fetchone()
    return bool(row and row[0])


class InferRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    task_type: Optional[str] = Field(default=None, description="Missing defaults to free_text")
    cache_mode: Optional[Literal["cosine", "cosine_struct", "full"]] = Field(default=None)


class C09NliRequest(BaseModel):
    premise: str
    hypothesis: str


@app.get("/")
def serve_console() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "demo_mode": EAIC_DEMO_MODE, "engine": LLM_ENGINE_LABEL}


@app.get("/v1/system/status")
def system_status() -> dict:
    checks = {"gateway": True, "postgres": False, "redis_cache": False, "redis_audit": False, "nlp_service": False}
    try:
        with get_pg_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
        checks["postgres"] = True
    except Exception:
        pass
    try:
        checks["redis_cache"] = bool(redis_cache.ping())
    except Exception:
        pass
    try:
        checks["redis_audit"] = bool(redis_audit.ping())
    except Exception:
        pass
    try:
        r = httpx.get(f"{NLP_SERVICE_URL}/health", timeout=1.5)
        checks["nlp_service"] = r.status_code == 200
    except Exception:
        pass
    healthy = sum(1 for v in checks.values() if v)
    return {
        "healthy_count": healthy,
        "total_count": len(checks),
        "checks": checks,
        "engine": LLM_ENGINE_LABEL,
        "demo_mode": EAIC_DEMO_MODE,
        "cosine_threshold": round(1.0 - cache_engine.max_cosine_dist, 4),
        "ttl_seconds": cache_engine.ttl_seconds,
    }


@app.get("/v1/audit/ledger")
def get_audit_ledger(limit: int = 15) -> dict:
    safe_limit = max(1, min(limit, 100))
    with get_pg_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT seq, trace_id, tenant_id, contract_id, path, task_type,
                   tier_used, cache_status, engine_name, cold_start,
                   latency_ms, energy_estimate_joules, created_at,
                   prev_hash, record_hash
            FROM audit_ledger
            ORDER BY seq DESC
            LIMIT %s;
            """,
            (safe_limit,),
        )
        rows = cur.fetchall()
        cur.execute(
            """
            SELECT
                COUNT(*),
                COUNT(*) FILTER (WHERE cache_status LIKE 'hit_%'),
                COUNT(*) FILTER (WHERE cache_status IN ('reject_struct_sig', 'reject_nli')),
                COALESCE(AVG(energy_estimate_joules) FILTER (WHERE tier_used != 'cache' AND energy_estimate_joules > 0), 0.0)
            FROM audit_ledger
            WHERE path = 'C' AND cache_status != 'auth_rejected';
            """
        )
        total_c, hits_c, blocked_c, avg_llm_j = cur.fetchone()

    hit_rate = round((hits_c / total_c) * 100.0, 1) if total_c else 0.0
    energy_saved = round(float(hits_c) * float(avg_llm_j or 0.0), 2)
    return {
        "rows": [
            {
                "seq": r[0],
                "trace_id": r[1],
                "tenant_id": r[2],
                "contract_id": r[3],
                "path": r[4],
                "task_type": r[5],
                "tier_used": r[6],
                "cache_status": r[7],
                "engine_name": r[8],
                "cold_start": r[9],
                "latency_ms": round(float(r[10]), 1),
                "energy_estimate_joules": round(float(r[11]), 2),
                "created_at": r[12].isoformat(),
                "prev_hash": r[13],
                "record_hash": r[14],
            }
            for r in rows
        ],
        "summary": {
            "total_requests": int(total_c),
            "cache_hits": int(hits_c),
            "hit_rate_pct": hit_rate,
            "unsafe_blocked": int(blocked_c),
            "energy_saved_joules": energy_saved,
        },
    }


@app.post("/v1/audit/verify")
def verify_audit_chain() -> dict:
    """Verify contiguous seq, SHA-256 hash chain, and external head_hash.json anchor."""
    genesis = "0" * 64
    with get_pg_conn() as conn, conn.cursor() as cur:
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

    expected_prev = genesis
    expected_seq = 1
    last_seq = 0
    last_hash = genesis

    for row in rows:
        (
            seq, trace_id, tenant_id, contract_id, path, task_type,
            tier_used, cache_status, engine_name, cold_start,
            prompt_tokens, completion_tokens, latency_ms,
            energy_estimate_joules, energy_method, created_at,
            prev_hash, record_hash,
        ) = row
        if seq != expected_seq:
            return {"valid": False, "detail": f"Sequence gap: expected seq={expected_seq}, got seq={seq}", "rows": len(rows)}
        if prev_hash != expected_prev:
            return {"valid": False, "detail": f"Broken prev_hash link at seq={seq}", "rows": len(rows)}

        dt = created_at.astimezone(timezone.utc) if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
        ordered = {
            "trace_id": str(trace_id),
            "tenant_id": str(tenant_id),
            "contract_id": str(contract_id),
            "path": str(path),
            "task_type": str(task_type),
            "tier_used": str(tier_used),
            "cache_status": str(cache_status),
            "engine_name": str(engine_name),
            "cold_start": bool(cold_start),
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "latency_ms": f"{float(latency_ms):.6f}",
            "energy_estimate_joules": f"{float(energy_estimate_joules):.6f}",
            "energy_method": str(energy_method),
            "created_at": dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }
        canonical = json.dumps(ordered, separators=(",", ":"), ensure_ascii=True, sort_keys=False)
        recomputed = hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()
        if recomputed != record_hash:
            return {"valid": False, "detail": f"Tampering detected at seq={seq} (hash mismatch)", "rows": len(rows)}

        expected_prev = record_hash
        expected_seq += 1
        last_seq = seq
        last_hash = record_hash

    anchor_path = Path(os.getenv("HEAD_HASH_FILE", "/var/lib/eaic/head_hash.json"))
    anchor_matched = False
    if anchor_path.exists():
        anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
        if anchor.get("last_seq") != last_seq or anchor.get("head_hash") != last_hash:
            return {
                "valid": False,
                "detail": f"Tail truncation detected vs external anchor (anchor seq={anchor.get('last_seq')}, db seq={last_seq})",
                "rows": len(rows),
            }
        anchor_matched = True

    label = f"Valid · seq 1..{last_seq}" + (" · Anchor Matched" if anchor_matched else "")
    return {"valid": True, "detail": label, "rows": len(rows), "last_seq": last_seq, "anchor_matched": anchor_matched}


@app.post("/v1/c09/nli")
def c09_nli(
    req: C09NliRequest,
    tenant: dict = Depends(authenticate_tenant),
    x_trace_id: Optional[str] = Header(default=None, alias="X-Trace-ID"),
) -> dict:
    """Path B (Contract C-09): Invariant 4 — never touches cache or cascade."""
    t0 = time.perf_counter()
    trace_id = x_trace_id or str(uuid.uuid4())
    resp = httpx.post(
        f"{NLP_SERVICE_URL}/nli/batch",
        json={"pairs": [{"premise": req.premise, "hypothesis": req.hypothesis}], "caller": "c09"},
        timeout=10.0,
    )
    resp.raise_for_status()
    data = resp.json()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    emit_audit_event(
        trace_id=trace_id,
        tenant_id=tenant["tenant_id"],
        contract_id="C-09",
        path="B",
        task_type="nli",
        tier_used="shared_nlp",
        cache_status="not_applicable",
        engine_name="cpu_mdeberta",
        cold_start=False,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=latency_ms,
        energy_estimate_joules=0.0,
    )
    return {"trace_id": trace_id, "result": data["results"][0], "latency_ms": round(latency_ms, 2)}


@app.post("/v1/c11/infer")
def infer_c11(
    req: InferRequest,
    tenant: dict = Depends(authenticate_tenant),
    x_trace_id: Optional[str] = Header(default=None, alias="X-Trace-ID"),
) -> dict:
    t0 = time.perf_counter()
    trace_id = x_trace_id or str(uuid.uuid4())
    task_type = req.task_type or "free_text"
    effective_cache_mode = (
        req.cache_mode if (EAIC_DEMO_MODE and req.cache_mode is not None) else DEFAULT_CACHE_MODE
    )
    base_model = cascade_client.tier3_model if task_type == "free_text" else cascade_client.tier1_model

    allowlisted = is_task_allowlisted(tenant["tenant_id"], task_type)
    pii_result = screen_input_pii(req.prompt)
    canonical = normalize_arabic(req.prompt)
    struct_sig = extract_struct_sig(canonical)

    cache_written = False
    cosine_sim = None
    nli_min_entailment = None
    candidate_struct_sig = None
    nli_detail = None

    # Invariant 1: PII-bearing or non-allowlisted request NEVER reads or writes cache
    if not allowlisted or pii_result["pii_input"]:
        cache_status = "bypass_pii_input" if pii_result["pii_input"] else "bypass_not_allowlisted"
        casc = cascade_client.infer(req.prompt, task_type)
        response_text = casc.response_text
        tier_used = casc.tier_used
        cold_start = casc.cold_start
        p_tok, c_tok = casc.prompt_tokens, casc.completion_tokens
        energy_j = casc.energy_estimate_joules
    else:
        lookup = cache_engine.lookup(
            raw_prompt=req.prompt,
            tenant_id=tenant["tenant_id"],
            task_type=task_type,
            base_model=base_model,
            adapter_id=DEFAULT_ADAPTER_ID,
            cache_mode=effective_cache_mode,
        )
        cache_status = lookup.status
        cosine_sim = lookup.cosine_sim
        nli_min_entailment = lookup.nli_min_entailment
        candidate_struct_sig = lookup.candidate_struct_sig
        nli_detail = lookup.nli_detail

        if lookup.hit and lookup.response_payload is not None:
            response_text = lookup.response_payload
            tier_used = "cache"
            cold_start = False
            p_tok, c_tok = 0, 0
            energy_j = 0.0
        else:
            casc = cascade_client.infer(req.prompt, task_type)
            response_text = casc.response_text
            tier_used = casc.tier_used
            cold_start = casc.cold_start
            p_tok, c_tok = casc.prompt_tokens, casc.completion_tokens
            energy_j = casc.energy_estimate_joules

            cache_written = cache_engine.write_guarded(
                allowlisted=allowlisted,
                pii_input=pii_result["pii_input"],
                embedding=lookup.embedding,
                canonical_query=lookup.canonical_query,
                struct_sig=lookup.struct_sig or struct_sig,
                response_payload=response_text,
                response_valid=casc.response_valid,
                tenant_id=tenant["tenant_id"],
                task_type=task_type,
                base_model=base_model,
                adapter_id=DEFAULT_ADAPTER_ID,
            )

    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    emit_audit_event(
        trace_id=trace_id,
        tenant_id=tenant["tenant_id"],
        contract_id="C-11",
        path="C",
        task_type=task_type,
        tier_used=tier_used,
        cache_status=cache_status,
        engine_name=LLM_ENGINE_LABEL if tier_used != "cache" else "masricache",
        cold_start=cold_start,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        latency_ms=total_latency_ms,
        energy_estimate_joules=energy_j,
    )

    return {
        "trace_id": trace_id,
        "tenant_id": tenant["tenant_id"],
        "task_type": task_type,
        "allowlisted": allowlisted,
        "cache_mode": effective_cache_mode,
        "cache_status": cache_status,
        "cache_written": cache_written,
        "cosine_sim": cosine_sim,
        "cosine_threshold": round(1.0 - cache_engine.max_cosine_dist, 4),
        "nli_min_entailment": nli_min_entailment,
        "nli_detail": nli_detail,
        "pii_screen": pii_result,
        "struct_sig": struct_sig,
        "candidate_struct_sig": candidate_struct_sig,
        "tier_used": tier_used,
        "engine_name": LLM_ENGINE_LABEL if tier_used != "cache" else "masricache",
        "cold_start": cold_start,
        "ttl_seconds": cache_engine.ttl_seconds,
        "latency_ms": round(total_latency_ms, 2),
        "energy_estimate_joules": round(energy_j, 4),
        "response": response_text,
    }
