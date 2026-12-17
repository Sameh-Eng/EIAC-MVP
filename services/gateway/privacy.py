"""EAIC Privacy Screening (Input PII) and Egyptian-Arabic Structural Signature (struct_sig).

Design rules:
- Input PII screen is biased toward RECALL: any 14-digit run (National ID), Egyptian mobile
  number, ETA 9-digit Tax Registration ID (NNN-NNN-NNN), GAFI commercial registry reference,
  or Egyptian IBAN sets pii_input=True -> bypass cache read & write.
- Egyptian National ID structural validator checks century digit (2 or 3), valid YYMMDD
  date, and valid governorate code (no invented check-digit algorithm).
- Egyptian negation detection covers:
  1. Standalone 'مش' (avoids false positives on 'مشروع'/'مشكلة'/'مشترك').
  2. Explicit 'ما...ش' AND assimilated 'م...تش' / common Egyptian verb circumfixes
     (catches all Table 2.1 thesis pairs: موافقتش، ملغتش، مسمحش، ماتحذفش، ماقدرش، معنديش، مفيش)
     while avoiding benign nouns ending in ش (معاش، مفتش، مفارش).
  3. Standard Arabic / dialectal negation particles (لا، لن، لم، ليس، غير، بلا، بدون، أرفض، رافض).
  4. Categorical 'ولا' ONLY when preceded by negation (avoids disjunctive 'أو/ولا' in questions).
- Full 5-slot struct_sig: negation polarity, normalized numbers (including spelled-out Arabic
  numerals), calendar dates, currencies, and canonical identifier/entity tags.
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
# Egyptian Tax Authority (ETA) 9-digit tax registration ID (e.g. 123-456-789 or labelled 9 digits)
RE_ETA_TAX_ID = re.compile(
    r"(?<!\d)\d{3}-\d{3}-\d{3}(?!\d)|(?:التسجيل\s+الضريبي|رقم\s+ضريبي|بطاقه\s+ضريبيه|tax\s*id)\s*[:#]?\s*\d{9}(?!\d)",
    re.IGNORECASE,
)
# GAFI Commercial Registry reference
RE_GAFI_REG = re.compile(
    r"(?:سجل\s+تجاري|السجل\s+التجاري|gafi)\s*(?:رقم)?\s*[:#]?\s*\d{4,10}",
    re.IGNORECASE,
)

# Structural slot extractors
RE_DATES = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
RE_NUMBERS = re.compile(r"\d+(?:\.\d+)?")
RE_ENTITY_CODES = re.compile(r"\b(?:HS|EGP|USD|EUR|GBP|SAR|ETA|GAFI|PDPL)\b", re.IGNORECASE)

# Spelled-out Arabic numeral tokens (normalized form: أ/إ/آ -> ا, ة -> ه, ى -> ي)
ARABIC_WORD_NUMBERS: dict[str, str] = {
    "صفر": "0",
    "واحد": "1",
    "واحده": "1",
    "اتنين": "2",
    "اثنين": "2",
    "اثنان": "2",
    "تلاته": "3",
    "ثلاثه": "3",
    "اربعه": "4",
    "خمسه": "5",
    "سته": "6",
    "سبعه": "7",
    "تمانيه": "8",
    "ثمانيه": "8",
    "تسعه": "9",
    "عشره": "10",
    "عشرين": "20",
    "تلاتين": "30",
    "ثلاثين": "30",
    "اربعين": "40",
    "خمسين": "50",
    "ستين": "60",
    "سبعين": "70",
    "تمانين": "80",
    "ثمانين": "80",
    "تسعين": "90",
    "ميه": "100",
    "مئه": "100",
    "مائه": "100",
    "ميتين": "200",
    "مائتين": "200",
    "الف": "1000",
    "الفين": "2000",
    "الاف": "1000",
    "مليون": "1000000",
    "مليار": "1000000000",
}

CURRENCY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?:^|\s)(?:جنيه|جنيها|جنيهات|ج\.م|egp)(?=\s|$|[.,،؟!])", re.IGNORECASE), "EGP"),
    (re.compile(r"(?:^|\s)(?:دولار|دولارات|usd|\$)(?=\s|$|[.,،؟!])", re.IGNORECASE), "USD"),
    (re.compile(r"(?:^|\s)(?:يورو|eur|€)(?=\s|$|[.,،؟!])", re.IGNORECASE), "EUR"),
    (re.compile(r"(?:^|\s)(?:ريال|ريالات|sar)(?=\s|$|[.,،؟!])", re.IGNORECASE), "SAR"),
    (re.compile(r"(?:^|\s)(?:استرليني|gbp|£)(?=\s|$|[.,،؟!])", re.IGNORECASE), "GBP"),
]

# Negation patterns (evaluated on normalize_arabic() output):
# 1. Standalone token 'مش' (avoids 'مشروع', 'مشكلة', 'مشترك')
RE_NEG_MISH = re.compile(r"(?:^|\s)(?:و)?مش(?=\s|$|[.,،؟!])")
# 2. Discontinuous circumfix 'ما...ش' + assimilated past 'م...تش' + common Egyptian assimilated verbs
#    Explicitly avoids benign nouns like 'معاش', 'مفتش', 'مفارش', 'مشمش'
RE_NEG_MASH = re.compile(
    r"(?:^|\s)(?:و)?(?:"
    r"ما\s*\S{2,}ش|"
    r"م\S{2,}تش|"
    r"مفيش|معنديش|معندوش|معندهاش|معندناش|معندهمش|"
    r"مقدرش|ميقدرش|موافقش|ميوافقش|مسمحش|ميسمحش|"
    r"ملغيش|محصلش|ميحصلش|معرفش|ميعرفش|مبوافقش|مبقاش|ملوش|ملهاش|ملهمش|مقبلش|متقبلش|محتاجش"
    r")(?=\s|$|[.,،؟!])"
)
# 3. Standard Arabic / dialectal negation particles (normalized: أرفض -> ارفض)
RE_NEG_OTHER = re.compile(r"(?:^|\s)(?:لا|لن|لم|ليس|ليست|غير|بلا|بدون|ارفض|رافض|رفضت)(?=\s|$|[.,،؟!])")
# 4. Categorical 'ولا' ONLY when preceded by negation
RE_NEG_WALA = re.compile(r"(?:ما\s*\S+ش|م\S{2,}تش|مش|لا|مفيش|معنديش|بدون)\s+ولا(?=\s|$)")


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
    """Recall-biased input PII screen. Any 14-digit run, EG mobile, IBAN, ETA Tax ID, or GAFI sets pii_input=True."""
    norm = normalize_arabic(text)
    fourteen = RE_14_DIGITS.findall(norm)
    mobiles = RE_EG_MOBILE.findall(norm)
    ibans = RE_EG_IBAN.findall(norm)
    eta_tax = RE_ETA_TAX_ID.findall(norm)
    gafi_reg = RE_GAFI_REG.findall(norm)

    reasons: list[str] = []
    if fourteen:
        structural_valid = any(is_valid_egyptian_national_id(d) for d in fourteen)
        reasons.append("egyptian_national_id_structural" if structural_valid else "fourteen_digit_run")
    if mobiles:
        reasons.append("egyptian_mobile")
    if ibans:
        reasons.append("egyptian_iban")
    if eta_tax:
        reasons.append("eta_tax_id")
    if gafi_reg:
        reasons.append("gafi_commercial_registry")

    return {"pii_input": len(reasons) > 0, "reasons": reasons}


def extract_struct_sig(text: str) -> dict:
    """Extract deterministic 5-slot structural signature (polarity, numbers, dates, currencies, entities)."""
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

    # 1. Dates
    dates = sorted(set(RE_DATES.findall(norm)))

    # 2. Numbers (digits + spelled-out Arabic numerals)
    num_tokens = set(RE_NUMBERS.findall(norm))
    for tok in re.findall(r"[^\s.,،؟!]+", norm):
        clean_tok = tok[1:] if tok.startswith("و") and len(tok) > 3 and tok[1:] in ARABIC_WORD_NUMBERS else tok
        if clean_tok in ARABIC_WORD_NUMBERS:
            num_tokens.add(ARABIC_WORD_NUMBERS[clean_tok])
    numbers = sorted(num_tokens)

    # 3. Currencies
    currencies: list[str] = []
    for pat, code in CURRENCY_PATTERNS:
        if pat.search(norm):
            currencies.append(code)
    currencies = sorted(set(currencies))

    # 4. Canonical domain entity/regulatory codes
    entities = sorted({m.upper() for m in RE_ENTITY_CODES.findall(norm)})

    return {
        "has_negation": len(neg_markers) > 0,
        "neg_markers": sorted(set(neg_markers)),
        "numbers": numbers,
        "dates": dates,
        "currencies": currencies,
        "entities": entities,
    }
