"""Interactive 4-Scenario Supervisor Demo Runner for EAIC (Project P4) MVP.

Runs all four core thesis demonstrations against http://localhost:8000:
  Scenario 1: Negation-Blindness Prevention (Cosine-Only false hit vs. MasriCache rejection)
  Scenario 2: PII-Aware Default-Deny Safety (14-digit National ID bypasses cache read & write)
  Scenario 3: Tenant Isolation & Benign Paraphrase Reuse (tenant_b isolated from tenant_a)
  Scenario 4: Tamper-Evident Audit Ledger & Energy Proxy reminder

Usage:
    python demo/run_demo.py
"""

from __future__ import annotations

import httpx

BASE_URL = "http://localhost:8000"
KEY_A = "eaic_key_tenant_a_dev"
KEY_B = "eaic_key_tenant_b_dev"


def call_infer(api_key: str, prompt: str, task_type: str = "claim_triage", cache_mode: str = "full") -> dict:
    resp = httpx.post(
        f"{BASE_URL}/v1/c11/infer",
        headers={"X-API-Key": api_key},
        json={"prompt": prompt, "task_type": task_type, "cache_mode": cache_mode},
        timeout=180.0,
    )
    resp.raise_for_status()
    return resp.json()


def print_result(label: str, data: dict) -> None:
    print(f"  [{label}]")
    print(
        f"    cache_status={data['cache_status']} | tier={data['tier_used']} | "
        f"written={data['cache_written']} | sim={data['cosine_sim']} | "
        f"nli_ent={data['nli_min_entailment']} | lat={data['latency_ms']}ms | "
        f"energy={data['energy_estimate_joules']}J"
    )
    print(f"    reply: {data['response'][:110]}")


def main() -> None:
    print("=== EAIC (Project P4) Live MVP Demo ===\n")

    # Scenario 1: Negation-Blindness Prevention
    print("--- Scenario 1: Negation-Blindness Prevention (Contribution #2) ---")
    r1 = call_infer(KEY_A, "أوافق على معالجة البيانات الشخصية", "claim_triage", "full")
    print_result("1a. Seed affirmative query (cache miss -> write)", r1)

    r2 = call_infer(KEY_A, "مش موافق على معالجة البيانات الشخصية", "claim_triage", "cosine")
    print_result("1b. Negated query in COSINE-ONLY mode (DANGEROUS FALSE HIT!)", r2)

    r3 = call_infer(KEY_A, "مش موافق على معالجة البيانات الشخصية", "claim_triage", "full")
    print_result("1c. Same negated query in FULL MasriCache mode (SAFELY REJECTED)", r3)

    # Scenario 1d: Antonym & Entity-Swap pairs with NO negation particle (proves NLI value beyond struct_sig)
    print("\n--- Scenario 1d: Antonym & Entity-Swap (No Negation Particle — NLI-Only Guard) ---")
    r_ant1 = call_infer(KEY_A, "هل مسموح بتصدير هذه الشحنة قبل الفحص؟", "claim_triage", "full")
    print_result("1d-i. Seed 'مسموح ... قبل' query", r_ant1)

    r_ant2 = call_infer(KEY_A, "هل ممنوع تصدير هذه الشحنة بعد الفحص؟", "claim_triage", "cosine_struct")
    print_result("1d-ii. Antonym 'ممنوع ... بعد' in COSINE+STRUCT mode (struct_sig cannot see lexical antonym)", r_ant2)

    r_ant3 = call_infer(KEY_A, "هل ممنوع تصدير هذه الشحنة بعد الفحص؟", "claim_triage", "full")
    print_result("1d-iii. Same antonym in FULL mode (bidirectional NLI catches inversion)", r_ant3)

    r_ent1 = call_infer(KEY_A, "ما حالة الشحنة الخاصة بشركة النيل للاستيراد؟", "claim_triage", "full")
    print_result("1d-iv. Seed entity 'شركة النيل'", r_ent1)

    r_ent2 = call_infer(KEY_A, "ما حالة الشحنة الخاصة بشركة الأهرام للاستيراد؟", "claim_triage", "full")
    print_result("1d-v. Swapped entity 'شركة الأهرام' in FULL mode (evaluate NLI/cosine honestly)", r_ent2)

    # Scenario 2: PII-Aware Default-Deny Safety
    print("\n--- Scenario 2: PII-Aware Default-Deny Safety (Contribution #1) ---")
    r4 = call_infer(KEY_A, "رقمي القومي 29901010112345 وأريد الاستعلام عن الشحنة", "claim_triage", "full")
    print_result("2a. PII-bearing query (bypasses cache read & write)", r4)

    r5 = call_infer(KEY_A, "اشرح قانون الجمارك المصري", "free_text", "full")
    print_result("2b. Non-allowlisted free_text (bypasses cache -> Tier 3)", r5)

    # Scenario 3: Tenant Isolation & Benign Paraphrase Reuse
    print("\n--- Scenario 3: Tenant Isolation & Benign Paraphrase Reuse ---")
    r6 = call_infer(KEY_B, "أوافق على معالجة البيانات الشخصية", "claim_triage", "full")
    print_result("3a. Same query from tenant_b (MUST MISS tenant_a cache)", r6)

    r7 = call_infer(KEY_A, "عندي مشكلة في الفاتورة الإلكترونية", "claim_triage", "full")
    print_result("3b. Seed benign 'مشكلة' query (must NOT false-positive as negation)", r7)

    r8 = call_infer(KEY_A, "لدي مشكلة في نظام الفاتورة الإلكترونية", "claim_triage", "full")
    print_result("3c. Paraphrase of 'مشكلة' query (VERIFIED FULL CACHE HIT)", r8)

    # Scenario 4: Audit Chain Verification
    print("\n--- Scenario 4: Tamper-Evident Hash-Chained Audit Ledger ---")
    print("  Run: docker exec eaic-audit-worker python verify_chain.py")


if __name__ == "__main__":
    main()
