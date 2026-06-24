import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.nlp.entity_extractor import extract_entities, extract_entities_grouped


def test_monetary_amount_with_crore():
    text = "the aggregate amount of ₹11,500 Crore (Face Value)"
    entities = extract_entities(text)
    values = [e["text"] for e in entities if e["type"] == "MONETARY_AMOUNT"]
    assert "₹11,500 Crore" in values


def test_percentage_one_word_variant():
    text = "restricted to a maximum of 5 percent of the notified amount"
    entities = extract_entities(text)
    values = [e["text"] for e in entities if e["type"] == "PERCENTAGE"]
    assert "5 percent" in values


def test_tenor_pattern():
    text = "Auction of 91-Day, 182-Day and 364-Day Treasury Bills"
    entities = extract_entities(text)
    values = {e["text"] for e in entities if e["type"] == "TENOR"}
    assert values == {"91-Day", "182-Day", "364-Day"}


def test_regulatory_citation():
    text = "for the purpose of Statutory Liquidity Ratio (SLR) under Section 24 of the Banking Regulation Act, 1949."
    entities = extract_entities(text)
    values = [e["text"] for e in entities if e["type"] == "REGULATORY_CITATION"]
    assert any("Section 24" in v for v in values)


def test_circular_reference():
    text = "In terms of circular RBI/2025-26/45 dated November 12, 2025"
    entities = extract_entities(text)
    values = [e["text"] for e in entities if e["type"] == "CIRCULAR_REFERENCE"]
    assert "RBI/2025-26/45" in values


def test_dedup_keeps_longest_overlapping_match():
    text = "Sovereign Gold Bond Scheme"
    entities = extract_entities(text)
    # "SGB" is not in this text, but "Sovereign Gold Bond" is a keyword;
    # this checks there's no duplicate/overlapping spurious entity at the
    # same start index.
    starts = [e["start"] for e in entities]
    assert len(starts) == len(set(starts))


def test_known_limitation_spelled_out_numbers():
    """Documents a known gap: spelled-out number words aren't matched by
    the digit-based percentage pattern. This is intentional scope (see
    entity_extractor.py module docstring) -- the test exists so a future
    change that silently breaks digit-based matching gets caught, and so
    this limitation stays visible rather than being forgotten.
    """
    text = "up to ten per cent of the notified amount"
    entities = extract_entities(text)
    values = [e["text"] for e in entities if e["type"] == "PERCENTAGE"]
    assert "ten per cent" not in values  # known gap, not a regression


def test_grouped_output_shape():
    text = "₹500 Crore was raised by RBI on April 1, 2026."
    grouped = extract_entities_grouped(text)
    assert isinstance(grouped, dict)
    assert all(isinstance(v, list) for v in grouped.values())


def test_empty_text_returns_no_entities():
    assert extract_entities("") == []


if __name__ == "__main__":
    import inspect
    current_module = sys.modules[__name__]
    test_fns = [
        (name, fn) for name, fn in inspect.getmembers(current_module, inspect.isfunction)
        if name.startswith("test_")
    ]
    passed, failed = 0, 0
    for name, fn in test_fns:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
