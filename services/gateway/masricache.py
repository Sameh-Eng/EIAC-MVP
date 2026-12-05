"""MasriCache Engine for EAIC (Project P4) MVP.

Implements:
- Redis Open Source 8+ (query engine) HNSW vector index with 4-TAG pre-filter:
  tenant_id, task_type, base_model, adapter_id (Invariant 3: tenant isolation before retrieval).
- Shared Arabic canonicalization (normalize_arabic) across cache key, embedding, and struct_sig.
- Three ablation/demo modes:
  * cosine: cosine similarity >= tau only (demonstrates negation blindness)
  * cosine_struct: cosine + exact struct_sig match (Egyptian negation & numbers)
  * full: cosine + struct_sig + batched bidirectional NLI (k=NLI_TOP_K) with fail-closed deadlines
- Fail-closed boundary (Invariant 2): any timeout or error returns a cache miss.
- 5-condition write guard + mandatory EXPIRE TTL on every written key.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import httpx
import redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from privacy import extract_struct_sig, normalize_arabic, screen_input_pii

INDEX_NAME = "idx:masricache"
KEY_PREFIX = "eaic:cache:"


def _escape_tag(val: str) -> str:
    """Escape special RediSearch tag characters (e.g. colons/dots/hyphens in model tags)."""
    return "".join(f"\\{ch}" if ch in ",.<>{}[]\"':;!@#$%^&*()-+=~ " else ch for ch in val)


def _floats_to_bytes(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


@dataclass
class CacheLookupResult:
    hit: bool
    status: str
    response_payload: Optional[str] = None
    embedding: Optional[list[float]] = None
    canonical_query: str = ""
    struct_sig: Optional[dict] = None
    candidate_struct_sig: Optional[dict] = None
    matched_cache_id: Optional[str] = None
    cosine_sim: Optional[float] = None
    nli_min_entailment: Optional[float] = None
    nli_detail: Optional[dict] = None
    cache_latency_ms: float = 0.0


class MasriCache:
    def __init__(
        self,
        redis_client: redis.Redis,
        nlp_service_url: str,
        *,
        embedding_dim: int = 384,
        cosine_sim_threshold: float = 0.94,
        nli_entailment_threshold: float = 0.80,
        nli_top_k: int = 3,
        t_nli_ms: float = 3000.0,
        t_cache_ms: float = 3500.0,
        ttl_seconds: int = 3600,
    ) -> None:
        self.r = redis_client
        self.nlp_url = nlp_service_url.rstrip("/")
        self.embedding_dim = embedding_dim
        self.max_cosine_dist = max(0.0, 1.0 - cosine_sim_threshold)
        self.nli_entail_thresh = nli_entailment_threshold
        self.nli_top_k = nli_top_k
        self.t_nli_s = t_nli_ms / 1000.0
        self.t_cache_s = t_cache_ms / 1000.0
        self.ttl_seconds = ttl_seconds

    def ensure_index(self) -> None:
        try:
            self.r.ft(INDEX_NAME).info()
            return
        except Exception:
            pass

        schema = (
            TagField("tenant_id"),
            TagField("task_type"),
            TagField("base_model"),
            TagField("adapter_id"),
            TextField("canonical_query"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.embedding_dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH)
        self.r.ft(INDEX_NAME).create_index(fields=schema, definition=definition)

    def _get_embedding(self, canonical_query: str, timeout_s: float) -> Optional[list[float]]:
        if timeout_s <= 0:
            return None
        try:
            resp = httpx.post(
                f"{self.nlp_url}/embed",
                json={"texts": [canonical_query], "apply_prefix": True},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            return resp.json()["embeddings"][0]
        except Exception:
            return None

    def _run_bidirectional_nli(
        self, canonical_query: str, candidate_queries: list[str], timeout_s: float
    ) -> Optional[list[dict]]:
        """Short-circuiting bidirectional NLI: runs A->B first, skips B->A for any rejected candidate.

        Returns list of dicts per candidate with fwd/rev entailment & contradiction and short_circuited flag,
        or None on timeout/error.
        """
        if timeout_s <= 0 or not candidate_queries:
            return None
        t0 = time.perf_counter()
        fwd_pairs = [{"premise": canonical_query, "hypothesis": cand} for cand in candidate_queries]
        try:
            fwd_resp = httpx.post(
                f"{self.nlp_url}/nli/batch",
                json={"pairs": fwd_pairs, "caller": "cache_validation"},
                timeout=timeout_s,
            )
            fwd_resp.raise_for_status()
            fwd_raw = fwd_resp.json()["results"]
        except Exception:
            return None

        # Only run reverse B->A for candidates that passed forward A->B entailment check
        pass_indices = [
            i for i, r in enumerate(fwd_raw)
            if float(r["entailment"]) >= self.nli_entail_thresh and float(r["contradiction"]) < 0.25
        ]
        if not pass_indices:
            return [
                {
                    "min_entailment": float(r["entailment"]),
                    "max_contradiction": float(r["contradiction"]),
                    "fwd_entail": float(r["entailment"]),
                    "fwd_contra": float(r["contradiction"]),
                    "rev_entail": None,
                    "rev_contra": None,
                    "short_circuited": True,
                }
                for r in fwd_raw
            ]

        rem_s = timeout_s - (time.perf_counter() - t0)
        if rem_s <= 0:
            return None

        rev_pairs = [{"premise": candidate_queries[i], "hypothesis": canonical_query} for i in pass_indices]
        try:
            rev_resp = httpx.post(
                f"{self.nlp_url}/nli/batch",
                json={"pairs": rev_pairs, "caller": "cache_validation"},
                timeout=rem_s,
            )
            rev_resp.raise_for_status()
            rev_raw = rev_resp.json()["results"]
        except Exception:
            return None

        rev_map = {idx: rev_raw[pos] for pos, idx in enumerate(pass_indices)}
        out: list[dict] = []
        for i, fwd in enumerate(fwd_raw):
            f_ent, f_con = float(fwd["entailment"]), float(fwd["contradiction"])
            if i in rev_map:
                rev = rev_map[i]
                r_ent, r_con = float(rev["entailment"]), float(rev["contradiction"])
                out.append(
                    {
                        "min_entailment": min(f_ent, r_ent),
                        "max_contradiction": max(f_con, r_con),
                        "fwd_entail": f_ent,
                        "fwd_contra": f_con,
                        "rev_entail": r_ent,
                        "rev_contra": r_con,
                        "short_circuited": False,
                    }
                )
            else:
                out.append(
                    {
                        "min_entailment": f_ent,
                        "max_contradiction": f_con,
                        "fwd_entail": f_ent,
                        "fwd_contra": f_con,
                        "rev_entail": None,
                        "rev_contra": None,
                        "short_circuited": True,
                    }
                )
        return out

    def lookup(
        self,
        *,
        raw_prompt: str,
        tenant_id: str,
        task_type: str,
        base_model: str,
        adapter_id: str,
        cache_mode: str = "full",
    ) -> CacheLookupResult:
        t0 = time.perf_counter()
        deadline = t0 + self.t_cache_s

        # Single shared canonicalization for cache key, embedding input, and struct_sig
        canonical = normalize_arabic(raw_prompt)
        q_sig = extract_struct_sig(canonical)

        emb = self._get_embedding(canonical, timeout_s=max(0.05, deadline - time.perf_counter()))
        if emb is None:
            return CacheLookupResult(
                hit=False,
                status="miss_embed_error",
                canonical_query=canonical,
                struct_sig=q_sig,
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Invariant 3: TAG pre-filter applied BEFORE KNN vector retrieval
        pre_filter = (
            f"(@tenant_id:{{{_escape_tag(tenant_id)}}} "
            f"@task_type:{{{_escape_tag(task_type)}}} "
            f"@base_model:{{{_escape_tag(base_model)}}} "
            f"@adapter_id:{{{_escape_tag(adapter_id)}}})"
        )
        q = (
            Query(f"{pre_filter}=>[KNN {self.nli_top_k} @embedding $vec AS dist]")
            .sort_by("dist")
            .return_fields("cache_id", "canonical_query", "struct_sig", "response_payload", "dist")
            .dialect(2)
        )

        try:
            res = self.r.ft(INDEX_NAME).search(q, query_params={"vec": _floats_to_bytes(emb)})
        except Exception:
            return CacheLookupResult(
                hit=False,
                status="miss_redis_error",
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Filter by cosine distance <= (1 - tau)
        candidates = []
        for doc in res.docs:
            dist = float(getattr(doc, "dist", 1.0))
            if dist <= self.max_cosine_dist:
                candidates.append((doc, 1.0 - dist))

        if not candidates:
            return CacheLookupResult(
                hit=False,
                status="miss_cosine",
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Mode 1: cosine-only baseline (deliberately skips struct_sig & NLI for ablation/demo)
        if cache_mode == "cosine":
            top_doc, top_sim = candidates[0]
            try:
                top_cand_sig = json.loads(str(top_doc.struct_sig))
            except Exception:
                top_cand_sig = None
            return CacheLookupResult(
                hit=True,
                status="hit_cosine_only",
                response_payload=str(top_doc.response_payload),
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                candidate_struct_sig=top_cand_sig,
                matched_cache_id=str(top_doc.cache_id),
                cosine_sim=round(top_sim, 4),
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 1 Gate: structural signature match (negation markers + normalized numbers)
        struct_survivors = []
        first_cand_sig = None
        for doc, sim in candidates:
            try:
                cand_sig = json.loads(str(doc.struct_sig))
            except Exception:
                continue
            if first_cand_sig is None:
                first_cand_sig = cand_sig
            if cand_sig == q_sig:
                struct_survivors.append((doc, sim, cand_sig))

        if not struct_survivors:
            return CacheLookupResult(
                hit=False,
                status="reject_struct_sig",
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                candidate_struct_sig=first_cand_sig,
                cosine_sim=round(candidates[0][1], 4),
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Mode 2: cosine + struct_sig (skips NLI)
        if cache_mode == "cosine_struct":
            top_doc, top_sim, top_csig = struct_survivors[0]
            return CacheLookupResult(
                hit=True,
                status="hit_cosine_struct",
                response_payload=str(top_doc.response_payload),
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                candidate_struct_sig=top_csig,
                matched_cache_id=str(top_doc.cache_id),
                cosine_sim=round(top_sim, 4),
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Mode 3 (full): Stage 2 Batched Bidirectional NLI with fail-closed deadline (Invariant 2)
        remaining_s = min(self.t_nli_s, deadline - time.perf_counter())
        cand_texts = [str(doc.canonical_query) for doc, _, _ in struct_survivors]
        nli_scores = self._run_bidirectional_nli(canonical, cand_texts, timeout_s=remaining_s)

        if nli_scores is None:
            return CacheLookupResult(
                hit=False,
                status="miss_nli_timeout_or_error",
                embedding=emb,
                canonical_query=canonical,
                struct_sig=q_sig,
                candidate_struct_sig=struct_survivors[0][2],
                cosine_sim=round(struct_survivors[0][1], 4),
                cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        for (doc, sim, csig), score in zip(struct_survivors, nli_scores):
            if score["min_entailment"] >= self.nli_entail_thresh and score["max_contradiction"] < 0.25:
                return CacheLookupResult(
                    hit=True,
                    status="hit_full_verified",
                    response_payload=str(doc.response_payload),
                    embedding=emb,
                    canonical_query=canonical,
                    struct_sig=q_sig,
                    candidate_struct_sig=csig,
                    matched_cache_id=str(doc.cache_id),
                    cosine_sim=round(sim, 4),
                    nli_min_entailment=round(score["min_entailment"], 4),
                    nli_detail=score,
                    cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        return CacheLookupResult(
            hit=False,
            status="reject_nli",
            embedding=emb,
            canonical_query=canonical,
            struct_sig=q_sig,
            candidate_struct_sig=struct_survivors[0][2],
            cosine_sim=round(struct_survivors[0][1], 4),
            nli_min_entailment=round(nli_scores[0]["min_entailment"], 4),
            nli_detail=nli_scores[0],
            cache_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def write_guarded(
        self,
        *,
        allowlisted: bool,
        pii_input: bool,
        embedding: Optional[list[float]],
        canonical_query: str,
        struct_sig: dict,
        response_payload: str,
        response_valid: bool,
        tenant_id: str,
        task_type: str,
        base_model: str,
        adapter_id: str,
    ) -> bool:
        """5-Point Write Guard + mandatory EXPIRE TTL (for volatile-lru safety)."""
        output_clean = not screen_input_pii(response_payload)["pii_input"]
        if not (allowlisted and not pii_input and embedding is not None and output_clean and response_valid):
            return False

        cache_id = str(uuid.uuid4())
        key = f"{KEY_PREFIX}{cache_id}"
        expires_at = int(time.time()) + self.ttl_seconds
        query_hash = hashlib.sha256(canonical_query.encode("utf-8")).hexdigest()
        polarity = "negative" if struct_sig.get("has_negation") else "affirmative"

        pipe = self.r.pipeline()
        pipe.hset(
            key,
            mapping={
                "cache_id": cache_id,
                "tenant_id": tenant_id,
                "task_type": task_type,
                "base_model": base_model,
                "adapter_id": adapter_id,
                "canonical_query": canonical_query,
                "query_hash": query_hash,
                "embedding": _floats_to_bytes(embedding),
                "struct_sig": json.dumps(struct_sig, sort_keys=True, ensure_ascii=False),
                "response_payload": response_payload,
                "polarity": polarity,
                "expires_at": str(expires_at),
            },
        )
        pipe.expire(key, self.ttl_seconds)
        pipe.execute()
        return True
