"""Real-Redis integration tests for EAIC MasriCache (run against live Redis 8+ on localhost:6379).

Verifies what mocked unit tests cannot catch:
1. HNSW index creation + DIALECT 2 KNN query with special TAG chars (base_model='llama3.1:8b').
2. Every written cache key has a positive TTL (EXPIRE enforced for volatile-lru).
3. Invariant 1: PII-bearing write leaves Redis keyspace completely unchanged.
4. Invariant 3: Tenant B never retrieves Tenant A's cached entry.

Usage (while `docker compose up -d redis-cache` is running):
    python tests/test_redis_integration.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import redis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "gateway"))

from masricache import KEY_PREFIX, MasriCache

REDIS_URL = os.getenv("REDIS_CACHE_URL", "redis://localhost:6378/0")


def _unit_vec(dim: int = 384, hot_idx: int = 0) -> list[float]:
    v = [0.0] * dim
    v[hot_idx] = 1.0
    return v


def run_all() -> None:
    r = redis.from_url(REDIS_URL, decode_responses=False)
    r.ping()

    # Clean test keys before running
    for k in r.scan_iter(match=f"{KEY_PREFIX}*"):
        r.delete(k)

    cache = MasriCache(
        r,
        nlp_service_url="http://unused-in-test",
        embedding_dim=384,
        cosine_sim_threshold=0.94,
        nli_top_k=1,
        ttl_seconds=120,
    )
    cache.ensure_index()

    vec = _unit_vec(384, 0)
    model_with_special_chars = "llama3.1:8b"

    # 1. Write clean entry for tenant_a with model tag containing '.' and ':'
    wrote = cache.write_guarded(
        allowlisted=True,
        pii_input=False,
        embedding=vec,
        canonical_query="اوافق علي معالجه البيانات",
        struct_sig={"has_negation": False, "neg_markers": [], "numbers": []},
        response_payload="تم تسجيل الموافقة",
        response_valid=True,
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model=model_with_special_chars,
        adapter_id="none",
    )
    assert wrote is True, "Expected clean allowlisted entry to be written"

    # 2. Verify every cache key has a positive TTL
    keys_after_write = list(r.scan_iter(match=f"{KEY_PREFIX}*"))
    assert len(keys_after_write) == 1, f"Expected 1 cache key, found {len(keys_after_write)}"
    for k in keys_after_write:
        ttl = r.ttl(k)
        assert ttl > 0, f"Cache key {k} missing TTL (ttl={ttl})"

    # 3. Verify KNN query with escaped TAG ('llama3.1:8b') & DIALECT 2 hits for tenant_a
    cache._get_embedding = MagicMock(return_value=vec)
    hit_res = cache.lookup(
        raw_prompt="أوافق على معالجة البيانات",
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model=model_with_special_chars,
        adapter_id="none",
        cache_mode="cosine_struct",
    )
    assert hit_res.hit is True, f"Expected hit for tenant_a with escaped TAG, got {hit_res.status}"
    assert hit_res.cosine_sim is not None and hit_res.cosine_sim >= 0.99

    # 4. Invariant 3: tenant_b MUST NOT hit tenant_a's entry
    iso_res = cache.lookup(
        raw_prompt="أوافق على معالجة البيانات",
        tenant_id="tenant_b",
        task_type="claim_triage",
        base_model=model_with_special_chars,
        adapter_id="none",
        cache_mode="cosine",
    )
    assert iso_res.hit is False and iso_res.status == "miss_cosine", (
        f"Invariant 3 violated: tenant_b got {iso_res.status}"
    )

    # 5. Invariant 1: PII request leaves Redis keyspace completely unchanged
    wrote_pii = cache.write_guarded(
        allowlisted=True,
        pii_input=True,
        embedding=vec,
        canonical_query="رقمي القومي 29901010112345",
        struct_sig={"has_negation": False, "neg_markers": [], "numbers": ["29901010112345"]},
        response_payload="تم الاستلام",
        response_valid=True,
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model=model_with_special_chars,
        adapter_id="none",
    )
    assert wrote_pii is False
    keys_after_pii = list(r.scan_iter(match=f"{KEY_PREFIX}*"))
    assert keys_after_pii == keys_after_write, "Invariant 1 violated: PII write modified Redis keyspace"

    print("ALL 5 REAL-REDIS INTEGRATION TESTS PASSED (TAG escaping, DIALECT 2, TTL, I1, I3)")


if __name__ == "__main__":
    run_all()
