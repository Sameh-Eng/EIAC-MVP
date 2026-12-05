-- EAIC (Project P4) MVP PostgreSQL Schema
-- Stores: tenants, cache_allowlist, adapter_registry, audit_ledger (NO vectors, NO raw prompts/PII)

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. Tenants (Multi-tenant isolation)
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id      TEXT PRIMARY KEY,
    tenant_name    TEXT NOT NULL,
    api_key_hash   TEXT NOT NULL UNIQUE,
    egress_allowed BOOLEAN NOT NULL DEFAULT FALSE,
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Default-Deny Cache Allowlist (P1-approved task types only)
CREATE TABLE IF NOT EXISTS cache_allowlist (
    tenant_id      TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    task_type      TEXT NOT NULL,
    is_allowed     BOOLEAN NOT NULL DEFAULT FALSE,
    approved_by    TEXT NOT NULL DEFAULT 'P1_POLICY',
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, task_type)
);

-- 3. LoRA Adapter Registry (metadata only; artifact_uri is a local NVMe/filesystem path)
CREATE TABLE IF NOT EXISTS adapter_registry (
    adapter_id     TEXT PRIMARY KEY,
    base_model     TEXT NOT NULL,
    task_type      TEXT NOT NULL,
    artifact_uri   TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('active', 'staged', 'retired')),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Append-Only Tamper-Evident Audit Ledger
-- Verified strictly by monotonic seq BIGSERIAL.
-- NEVER stores raw prompts, PII, or cached response payloads.
CREATE TABLE IF NOT EXISTS audit_ledger (
    seq                    BIGSERIAL PRIMARY KEY,
    trace_id               TEXT NOT NULL UNIQUE,
    tenant_id              TEXT NOT NULL,
    contract_id            TEXT NOT NULL CHECK (contract_id IN ('C-09', 'C-10', 'C-11')),
    path                   TEXT NOT NULL CHECK (path IN ('A', 'B', 'C')),
    task_type              TEXT NOT NULL,
    tier_used              TEXT NOT NULL,
    cache_status           TEXT NOT NULL,
    engine_name            TEXT NOT NULL,
    cold_start             BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens          INTEGER NOT NULL DEFAULT 0,
    completion_tokens      INTEGER NOT NULL DEFAULT 0,
    latency_ms             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    energy_estimate_joules DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    energy_method          TEXT NOT NULL CHECK (energy_method IN ('proxy', 'nvml')) DEFAULT 'proxy',
    created_at             TIMESTAMPTZ NOT NULL,
    prev_hash              CHAR(64) NOT NULL,
    record_hash            CHAR(64) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_ledger_tenant_seq ON audit_ledger (tenant_id, seq);

-- 5. Least-Privilege INSERT-Only Role for Single Ordered Audit Worker
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'eaic_audit_writer') THEN
        CREATE ROLE eaic_audit_writer LOGIN PASSWORD 'eaic_audit_writer_dev_pw';
    END IF;
END
$$;

REVOKE ALL ON TABLE audit_ledger FROM eaic_audit_writer;
GRANT INSERT, SELECT ON TABLE audit_ledger TO eaic_audit_writer;
GRANT USAGE, SELECT ON SEQUENCE audit_ledger_seq_seq TO eaic_audit_writer;

-- Explicitly ensure no UPDATE / DELETE / TRUNCATE privileges exist for the writer role
REVOKE UPDATE, DELETE, TRUNCATE ON TABLE audit_ledger FROM eaic_audit_writer;

-- 6. Seed Data for MVP Demo (2 tenants, allowlisted claim_triage, baseline adapter_id='none')
-- Dev API Keys:
--   tenant_a -> eaic_key_tenant_a_dev
--   tenant_b -> eaic_key_tenant_b_dev
INSERT INTO tenants (tenant_id, tenant_name, api_key_hash, egress_allowed, is_active)
VALUES
    ('tenant_a', 'Egyptian Customs Authority (Demo)', encode(digest('eaic_key_tenant_a_dev', 'sha256'), 'hex'), FALSE, TRUE),
    ('tenant_b', 'Egyptian Tax Authority (Demo)',     encode(digest('eaic_key_tenant_b_dev', 'sha256'), 'hex'), FALSE, TRUE)
ON CONFLICT (tenant_id) DO NOTHING;

-- Default-deny: only explicitly listed & is_allowed=TRUE task_types may touch MasriCache
INSERT INTO cache_allowlist (tenant_id, task_type, is_allowed, approved_by)
VALUES
    ('tenant_a', 'claim_triage', TRUE, 'P1_APPROVED_MVP'),
    ('tenant_b', 'claim_triage', TRUE, 'P1_APPROVED_MVP')
ON CONFLICT (tenant_id, task_type) DO NOTHING;

-- Baseline adapter_id = 'none' until LoRA adapters are trained in Grad II
INSERT INTO adapter_registry (adapter_id, base_model, task_type, artifact_uri, status)
VALUES
    ('none', 'base_unadapted', 'all', 'local://none', 'active')
ON CONFLICT (adapter_id) DO NOTHING;
