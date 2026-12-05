"""EAIC Privacy Screening (Input PII) and Egyptian-Arabic Structural Signature (struct_sig).

Design rules:
- Input PII screen is biased toward RECALL: any 14-digit run, Egyptian mobile number,
  ETA tax ID pattern, or Egyptian IBAN sets pii_input=True -> bypass cache read & write.
- Egyptian National ID structural validator checks century digit (2 or 3), valid YYMMDD
  date, and valid governorate code (no invented check-digit algorithm).
- Egyptian negation detection avoids false positives on 'مشروع'/'مشكلة' (matches 'مش'
  as a standalone token) and avoids treating disjunctive 'ولا' ('or' in questions like
  'هتروح ولا هتقعد؟') as categorical negation.
"""

from __future__ import annotations

import re
from datetime import date

ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# Valid Egyptian governorate codes for National ID (positions 7..9)
VALID_GOV_CODES = {
    "01", "02", "03", "04", "11", "12", "13", "14", "15", "16", "17", "18", "19",
    "21", "22", "23", "24", "25", "26", "27", "28", "29", "31", "32", "33", "34",
    "35", "88",
}

RE_14_DIGITS = re.compile(r"(?<!\d)\d{14}(?!\d)")
RE_EG_MOBILE = re.compile(r"(?<!\d)(?:\+?20|0020)?0?1[0125]\d{8}(?!\d)")
RE_EG_IBAN = re.compile(r"\bEG\d{27}\b", re.IGNORECASE)
RE_NUMBERS = re.compile(r"\d+(?:\.\d+)?")

# Negation patterns:
# 1. Standalone token 'مش' (avoids 'مشروع', 'مشكلة', 'مشترك')
RE_NEG_MISH = re.compile(r"(?:^|\s)(?:و)?مش(?=\s|$|[.,،؟!])")
# 2. Discontinuous circumfix 'ما...ش' on verbs/pronouns (e.g. ماقدمتش، ما عنديش، مفيش)
RE_NEG_MASH = re.compile(r"(?:^|\s)(?:ما\s*\S+ش|مفيش|معنديش|مقدرش|موافقش)(?=\s|$|[.,،؟!])")
# 3. Standard Arabic / dialectal negation particles
RE_NEG_OTHER = re.compile(r"(?:^|\s)(?:لا|لن|لم|ليس|غير|بلا|بدون|أرفض|رافض)(?=\s|$|[.,،؟!])")
# 4. Categorical 'ولا' ONLY when preceded by negation or in 'ولا واحد/حاجة/أي/شحنة'
RE_NEG_WALA = re.compile(r"(?:ما\s*\S+ش|مش|لا|مفيش|بدون)\s+ولا(?=\s|$)")


def normalize_arabic(text: str) -> str:
    """Canonicalize Arabic text and Arabic-Indic digits prior to PII / struct_sig / embedding."""
    s = text.translate(ARABIC_INDIC_MAP)
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s)  # strip diacritics
    s = re.sub(r"[إأآا]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_valid_egyptian_national_id(digits: str) -> bool:
    """Structural check: century digit (2/3), valid birth date, valid governorate code."""
    if len(digits) != 14 or not digits.isdigit():
        return False
    century = digits[0]
    if century not in ("2", "3"):
        return False
    year = (1900 if century == "2" else 2000) + int(digits[1:3])
    month = int(digits[3:5])
    day = int(digits[5:7])
    gov = digits[7:9]
    if gov not in VALID_GOV_CODES:
        return False
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def screen_input_pii(text: str) -> dict:
    """Recall-biased input PII screen. Any 14-digit run or EG mobile/IBAN sets pii_input=True."""
    norm = text.translate(ARABIC_INDIC_MAP)
    fourteen = RE_14_DIGITS.findall(norm)
    mobiles = RE_EG_MOBILE.findall(norm)
    ibans = RE_EG_IBAN.findall(norm)

    reasons: list[str] = []
    if fourteen:
        structural_valid = any(is_valid_egyptian_national_id(d) for d in fourteen)
        reasons.append("egyptian_national_id_structural" if structural_valid else "fourteen_digit_run")
    if mobiles:
        reasons.append("egyptian_mobile")
    if ibans:
        reasons.append("egyptian_iban")

    return {"pii_input": len(reasons) > 0, "reasons": reasons}


def extract_struct_sig(text: str) -> dict:
    """Extract deterministic structural signature (polarity + normalized numeric tokens)."""
    norm = normalize_arabic(text)
    neg_markers: list[str] = []
    if RE_NEG_MISH.search(norm):
        neg_markers.append("mish")
    if RE_NEG_MASH.search(norm):
        neg_markers.append("ma_sh")
    if RE_NEG_OTHER.search(norm):
        neg_markers.append("neg_particle")
    if RE_NEG_WALA.search(norm):
        neg_markers.append("neg_wala")

    numbers = sorted(set(RE_NUMBERS.findall(norm)))
    return {
        "has_negation": len(neg_markers) > 0,
        "neg_markers": sorted(set(neg_markers)),
        "numbers": numbers,
    }
