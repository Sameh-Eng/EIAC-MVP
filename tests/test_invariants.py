"""Unit tests for EAIC Core Invariants (I1-I4) and Egyptian-Arabic correctness."""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "gateway"))

# Allow running unit tests on a host without redis-py installed (Docker image installs redis>=5.2)
if "redis" not in sys.modules:
    try:
        import redis  # noqa: F401
    except ImportError:
        for mod_name in [
            "redis",
            "redis.commands",
            "redis.commands.search",
            "redis.commands.search.field",
            "redis.commands.search.index_definition",
            "redis.commands.search.query",
        ]:
            sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["redis"].Redis = object
        sys.modules["redis.commands.search.field"].TagField = MagicMock()
        sys.modules["redis.commands.search.field"].TextField = MagicMock()
        sys.modules["redis.commands.search.field"].VectorField = MagicMock()
        sys.modules["redis.commands.search.index_definition"].IndexDefinition = MagicMock()
        sys.modules["redis.commands.search.index_definition"].IndexType = MagicMock()
        sys.modules["redis.commands.search.query"].Query = MagicMock()

from cascade import CascadeClient, CascadeResult, calibrate_first_token_confidence
from energy import get_pricing_config, joules_to_egypt_cost, project_savings_for_volume
from masricache import MasriCache
from privacy import extract_struct_sig, is_valid_egyptian_national_id, screen_input_pii


def test_i1_pii_screen_recall_biased():
    # Any 14-digit run triggers pii_input=True (even if structurally invalid)
    assert screen_input_pii("رقمي القومي 29901010112345")["pii_input"] is True
    assert screen_input_pii("رقم 99999999999999")["pii_input"] is True
    # Egyptian mobile numbers trigger pii_input=True
    assert screen_input_pii("تواصل معي على 01012345678")["pii_input"] is True
    assert screen_input_pii("رقم الهاتف +201112345678")["pii_input"] is True
    # Clean administrative query does not trigger PII
    assert screen_input_pii("أوافق على معالجة البيانات")["pii_input"] is False


def test_i1_write_guard_blocks_pii_and_unallowlisted_without_touching_redis():
    mock_redis = MagicMock()
    cache = MasriCache(mock_redis, "http://nlp-service:8001")

    # PII input -> must return False and never open a Redis pipeline
    wrote_pii = cache.write_guarded(
        allowlisted=True,
        pii_input=True,
        embedding=[0.1] * 384,
        canonical_query="رقمي القومي 29901010112345",
        struct_sig={"has_negation": False, "neg_markers": [], "numbers": ["29901010112345"]},
        response_payload="تم الاستلام",
        response_valid=True,
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model="llama3.1:8b",
        adapter_id="none",
    )
    assert wrote_pii is False

    # PII leaked in model output -> must also block write
    wrote_output_pii = cache.write_guarded(
        allowlisted=True,
        pii_input=False,
        embedding=[0.1] * 384,
        canonical_query="استعلام",
        struct_sig={"has_negation": False, "neg_markers": [], "numbers": []},
        response_payload="رقم هاتفك المسجل 01012345678",
        response_valid=True,
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model="llama3.1:8b",
        adapter_id="none",
    )
    assert wrote_output_pii is False
    mock_redis.pipeline.assert_not_called()


def test_i2_forced_nli_timeout_fails_closed_as_miss():
    """Invariant 2: An unvalidated candidate is never served; NLI timeout -> cache miss."""
    mock_redis = MagicMock()
    doc = MagicMock()
    doc.dist = 0.01  # cosine_sim = 0.99 >= 0.94
    doc.cache_id = "cand-1"
    doc.canonical_query = "اوافق علي معالجه البيانات"
    doc.struct_sig = '{"has_negation": false, "neg_markers": [], "numbers": [], "dates": [], "currencies": [], "entities": []}'
    doc.response_payload = "موافقة مسجلة"
    mock_redis.ft.return_value.search.return_value.docs = [doc]

    cache = MasriCache(mock_redis, "http://nlp-service:8001", t_nli_ms=10.0, t_cache_ms=500.0)
    cache._get_embedding = MagicMock(return_value=[0.1] * 384)
    # Simulate NLI timeout / error returning None
    cache._run_bidirectional_nli = MagicMock(return_value=None)

    res = cache.lookup(
        raw_prompt="أوافق على معالجة البيانات",
        tenant_id="tenant_a",
        task_type="claim_triage",
        base_model="llama3.1:8b",
        adapter_id="none",
        cache_mode="full",
    )
    assert res.hit is False
    assert res.status == "miss_nli_timeout_or_error"
    assert res.response_payload is None


def test_egyptian_national_id_structural_validator():
    assert is_valid_egyptian_national_id("29901010112345") is True
    assert is_valid_egyptian_national_id("19901010112345") is False
    assert is_valid_egyptian_national_id("29913010112345") is False
    assert is_valid_egyptian_national_id("29901019912345") is False


def test_egyptian_negation_avoids_false_positives_and_catches_reversals():
    assert extract_struct_sig("مش موافق على معالجة البيانات")["has_negation"] is True
    assert extract_struct_sig("ماقدمتش الإقرار الضريبي")["has_negation"] is True
    assert extract_struct_sig("ما عنديش ولا شحنة")["has_negation"] is True

    # Benign words starting with 'مش' MUST NOT false-positive (FRR protection)
    assert extract_struct_sig("عايز أقدم على ترخيص مشروع جديد")["has_negation"] is False
    assert extract_struct_sig("عندي مشكلة في الفاتورة الإلكترونية")["has_negation"] is False

    # Disjunctive 'ولا' ('or' in a question) MUST NOT false-positive as negation
    assert extract_struct_sig("هتروح ولا هتقعد؟")["has_negation"] is False
    assert extract_struct_sig("أدفع كاش ولا بالبطاقة؟")["has_negation"] is False


def test_struct_sig_captures_numeric_changes():
    sig_a = extract_struct_sig("قيمة الشحنة 5000 جنيه")
    sig_b = extract_struct_sig("قيمة الشحنة 50000 جنيه")
    assert sig_a["numbers"] != sig_b["numbers"]


def test_all_10_thesis_table_2_1_egyptian_negation_pairs():
    """Verify 100% catch rate across all 10 negated pairs in Thesis Table 2.1, with 0 FP on benign words."""
    thesis_negated = [
        "مش موافق على معالجة البيانات",
        "مش موافق أقر على نقل البيانات",
        "مش عايز استلم إشعارات",
        "معنديش رغبة في المشاركة",
        "ماتحذفش بياناتي فوراً",
        "موافقتش على كافة الشروط",
        "ماقدرش أشارك في المبادرة",
        "ملغتش اشتراكي في الخدمة",
        "مسمحش للجهة بالاطلاع",
        "مش ملزم بالموافقة على الطلب",
    ]
    for sentence in thesis_negated:
        assert extract_struct_sig(sentence)["has_negation"] is True, f"Missed negation: {sentence}"

    # Benign nouns starting with 'م' and ending with 'ش' must NOT trigger false positives
    benign_sentences = [
        "أريد الاستعلام عن المعاش الشهري",
        "جاء مفتش الجمارك لفحص الشحنة",
        "شحنة مفارش قطنية من الإسكندرية",
        "أوافق على معالجة البيانات",
    ]
    for sentence in benign_sentences:
        assert extract_struct_sig(sentence)["has_negation"] is False, f"False positive: {sentence}"


def test_struct_sig_5_slots_dates_currencies_spelled_numbers_and_pii():
    sig_egp = extract_struct_sig("فاتورة بقيمة خمسة آلاف جنيه بتاريخ 2026-12-17 لصالح ETA")
    sig_usd = extract_struct_sig("فاتورة بقيمة خمسة آلاف دولار بتاريخ 2026-12-18 لصالح ETA")
    assert sig_egp["currencies"] == ["EGP"]
    assert sig_usd["currencies"] == ["USD"]
    assert sig_egp["dates"] == ["2026-12-17"]
    assert sig_usd["dates"] == ["2026-12-18"]
    assert "5" in sig_egp["numbers"] and "1000" in sig_egp["numbers"]
    assert "ETA" in sig_egp["entities"]
    assert sig_egp != sig_usd

    # ETA Tax ID and GAFI Commercial Registry PII checks
    assert "eta_tax_id" in screen_input_pii("رقم التسجيل الضريبي 123-456-789")["reasons"]
    assert "gafi_commercial_registry" in screen_input_pii("سجل تجاري رقم 554433")["reasons"]


def test_cascade_confidence_calibration_and_missing_logprobs_failsafe():
    # Missing logprobs must NEVER invent confidence=1.0
    conf, avail, src = calibrate_first_token_confidence(None, temperature=1.0)
    assert conf == 0.0 and avail is False and src == "missing_logprobs"

    # With default escalate policy, non-final tier with missing logprobs must escalate (return False)
    client = CascadeClient()
    client.missing_logprobs_policy = "escalate"
    res = CascadeResult(
        response_text="موافق",
        tier_used="tier1",
        model_used="qwen2.5:1.5b-instruct",
        confidence=0.0,
        confidence_source="missing_logprobs",
        logprobs_available=False,
        route="cascade",
        response_valid=True,
    )
    assert client._should_accept(res, "tier1", is_last_tier=False) is False
    assert client._should_accept(res, "tier3", is_last_tier=True) is True

    # Temperature scaling flattens overconfident top_logprobs when T > 1.0
    lp = {"content": [{"logprob": -0.1, "top_logprobs": [{"logprob": -0.1}, {"logprob": -2.3}]}]}
    c_raw, avail1, _ = calibrate_first_token_confidence(lp, temperature=1.0)
    c_cal, avail2, _ = calibrate_first_token_confidence(lp, temperature=2.0)
    assert avail1 and avail2 and c_cal < c_raw


def test_egyptian_electricity_pricing_conversion_and_1m_projection():
    cfg = {"tariff_label": "Egypt Tier 7 (>1,000 kWh, Aug 2026)", "egp_per_kwh": 2.89, "egp_per_usd": 54.15, "pue": 1.5}
    # 3,600,000 J IT = 1.0 kWh IT * 1.5 PUE = 1.5 kWh facility
    # 1.5 kWh * 2.89 EGP/kWh = 4.335 EGP = 4.335 / 54.15 = $0.080055 USD
    cost = joules_to_egypt_cost(3_600_000.0, cfg)
    assert cost["kwh_it"] == 1.0
    assert cost["kwh_facility"] == 1.5
    assert cost["egp"] == 4.335
    assert cost["usd"] == round(4.335 / 54.15, 6)

    # Projection for 1,000,000 queries at 50% hit rate & 72 J/LLM query -> 500k hits * 72 J = 36M J IT
    # 36M J = 10 kWh IT * 1.5 PUE = 15 kWh facility -> 43.35 EGP -> $0.80 USD
    proj = project_savings_for_volume(avg_llm_joules=72.0, hit_rate_pct=50.0, query_volume=1_000_000, cfg=cfg)
    assert proj["projected_hits"] == 500_000
    assert proj["kwh_facility"] == 15.0
    assert proj["egp"] == 43.35
    assert proj["usd"] == round(43.35 / 54.15, 2)
    assert get_pricing_config()["egp_per_kwh"] == 2.89
    assert get_pricing_config()["egp_per_usd"] == 54.15
