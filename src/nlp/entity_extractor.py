"""
Financial entity extraction for RBI / regulatory press releases.

Design note: a generic NER model (spaCy's en_core_web_sm, etc.) is trained
on news/Wikipedia text and doesn't reliably recognize domain-specific
constructs like "91-Day Treasury Bills", "Section 24 of the Banking
Regulation Act, 1949", or "₹11,500 Crore" as single coherent entities --
it tends to split them oddly or miss them. Since RBI press releases follow
fairly consistent drafting conventions, a rule-based extractor tuned to
those conventions gets higher precision on this specific domain than a
general-purpose model would, at the cost of not generalizing to unrelated
text. That tradeoff is documented and measured in src/evaluation/.

Each extractor function returns a list of Entity dicts with the matched
text, a type label, and the character span in the source text, so results
can be scored against hand-labeled spans (see run_eval.py).
"""

import re

# --- Patterns ------------------------------------------------------------

_MONETARY_AMOUNT = re.compile(
    r"₹\s?[\d,]+(?:\.\d+)?\s?(?:Crore|crore|Lakh|lakh)?(?:/-)?"
)

_PERCENTAGE = re.compile(
    r"\d+(?:\.\d+)?\s?(?:per\s*cent|percent|%)"
)

_TENOR = re.compile(
    r"\b\d+-Day\b"
)

_DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2},\s*\d{4}\b"
)

_REGULATORY_CITATION = re.compile(
    r"Section\s+\d+[A-Za-z]?\s+of\s+the\s+[A-Z][A-Za-z ,]+?\sAct,\s*\d{4}"
)

_LEGAL_REFERENCE = re.compile(
    r"\b[A-Z][A-Za-z]*(?:\s[A-Z][A-Za-z]*){0,5}\s(?:Act|Regulations),\s*\d{4}"
)

_CIRCULAR_REFERENCE = re.compile(
    r"\bRBI/\d{4}-\d{2,4}/\d+\b"
)

# Keyword lists are matched case-sensitively on the canonical capitalisation
# RBI uses in its own releases, to avoid false positives on lowercase
# incidental usage (e.g. "government securities market" as a generic noun
# phrase vs. "Government Securities" as the named instrument).
_INSTRUMENTS = [
    "Sovereign Gold Bond", "SGB", "Treasury Bills", "Treasury Bill",
    "Government Securities", "State Government Securities", "G-Sec",
    "Cash Management Bills", "Floating Rate Bonds",
]

_ORGANIZATIONS = [
    "Reserve Bank of India", "RBI", "Public Debt Office", "IBJA",
    "SEBI", "NBFC", "Retail Direct",
]


def _find_keyword_entities(text, keywords, entity_type):
    entities = []
    for kw in keywords:
        for m in re.finditer(re.escape(kw), text):
            entities.append({
                "text": m.group(),
                "type": entity_type,
                "start": m.start(),
                "end": m.end(),
            })
    return entities


def _find_pattern_entities(text, pattern, entity_type):
    return [
        {"text": m.group().strip(), "type": entity_type, "start": m.start(), "end": m.end()}
        for m in pattern.finditer(text)
    ]


def extract_entities(text):
    """Returns all extracted entities across every category, sorted by
    position in the source text. Overlapping keyword matches (e.g. 'SGB'
    inside a longer instrument mention) are deduplicated, keeping the
    longest span at a given start position.
    """
    entities = []
    entities += _find_pattern_entities(text, _MONETARY_AMOUNT, "MONETARY_AMOUNT")
    entities += _find_pattern_entities(text, _PERCENTAGE, "PERCENTAGE")
    entities += _find_pattern_entities(text, _TENOR, "TENOR")
    entities += _find_pattern_entities(text, _DATE, "DATE")
    entities += _find_pattern_entities(text, _REGULATORY_CITATION, "REGULATORY_CITATION")
    entities += _find_pattern_entities(text, _LEGAL_REFERENCE, "LEGAL_REFERENCE")
    entities += _find_pattern_entities(text, _CIRCULAR_REFERENCE, "CIRCULAR_REFERENCE")
    entities += _find_keyword_entities(text, _INSTRUMENTS, "INSTRUMENT")
    entities += _find_keyword_entities(text, _ORGANIZATIONS, "ORGANIZATION")

    # Dedup: if two entities start at the same index, keep the longer one
    # (handles "SGB" matching inside a span already captured by a longer
    # instrument keyword, or similar keyword overlaps).
    by_start = {}
    for ent in entities:
        existing = by_start.get(ent["start"])
        if existing is None or (ent["end"] - ent["start"]) > (existing["end"] - existing["start"]):
            by_start[ent["start"]] = ent

    return sorted(by_start.values(), key=lambda e: e["start"])


def extract_entities_grouped(text):
    """Convenience wrapper returning entities grouped by type, for the
    API response shape -- e.g. {"MONETARY_AMOUNT": ["₹11,500 Crore"], ...}
    """
    grouped = {}
    for ent in extract_entities(text):
        grouped.setdefault(ent["type"], []).append(ent["text"])
    return grouped
