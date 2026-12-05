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
    doc.struct_sig = '{"has_negation": false, "neg_markers": [], "numbers": []}'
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
