# EAIC (Project P4) — MVP Foundation

## 1. Laptop Setup (RTX 4060 8 GB + Core i9-14900HX + 32 GB RAM)
1. **WSL2 Memory Cap:** Create or edit `C:\Users\<YourUser>\.wslconfig` so Docker isn't capped at 16 GB:
   ```ini
   [wsl2]
   memory=24GB
   ```
   Then run `wsl --shutdown` in PowerShell.
2. **Ollama Host Binding (for Docker -> Host):** Set system environment variable `OLLAMA_HOST=0.0.0.0:11434` and configure `OLLAMA_MAX_LOADED_MODELS=2` (keep Tier 1 + Tier 2 warm; treat Tier 3 as a separate run or log `cold_start=true`).
3. **Copy config:**
   ```powershell
   Copy-Item .env.example .env
   ```

## 2. Run Step 0 Hardware & Calibration Spike (Do First)
Measures `e5-small` cosine similarities (with `query: ` prefix), `mDeBERTa` batch-of-6 CPU latency, and optional Ollama cold/warm latency + logprobs:
```powershell
pip install -r scripts/requirements-spike.txt
python scripts/step0_spike.py
python scripts/step0_spike.py --ollama-model qwen2.5:1.5b-instruct
```
Use the output to tune `T_NLI_MS`, `T_CACHE_MS`, and `COSINE_SIM_THRESHOLD` in `.env`.

## 3. Start Step 1 Stack (PostgreSQL, Redis 8+ Cache, Dedicated Redis Audit, Audit Worker, Gateway)
```powershell
docker compose up --build -d
```

## 4. Test Gateway & Verify Tamper-Evident Audit Chain
```powershell
# Send an allowlisted clean request (tenant_a)
curl -X POST http://localhost:8000/v1/c11/infer `
  -H "Content-Type: application/json" `
  -H "X-API-Key: eaic_key_tenant_a_dev" `
  -d '{"prompt":"أوافق على معالجة البيانات","task_type":"claim_triage"}'

# Send a PII-bearing request (Invariant 1: bypasses cache)
curl -X POST http://localhost:8000/v1/c11/infer `
  -H "Content-Type: application/json" `
  -H "X-API-Key: eaic_key_tenant_a_dev" `
  -d '{"prompt":"رقمي القومي 29901010112345","task_type":"claim_triage"}'

# Verify SHA-256 hash chain + external head_hash anchor
docker exec eaic-audit-worker python verify_chain.py
```

## 5. Run Invariant & Egyptian-Arabic Unit Tests
```powershell
pip install pytest
pytest tests/test_invariants.py -v
```
