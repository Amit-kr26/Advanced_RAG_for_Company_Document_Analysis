from src.schemas import (
    BooleanExtraction,
    NameExtraction,
    NamesExtraction,
    NumberExtraction,
)
from src.verification import (
    normalize_currency,
    parse_decimal,
    scale_factor,
    verify_extraction,
)

CHUNK = {
    "chunk_id": "doc1-c000001",
    "document_id": "doc1",
    "page": 78,
    "text": "Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022. Operating income rose to $5,000 thousand.",
}
CHUNKS = [CHUNK]


def number(**overrides):
    base = {
        "status": "answered",
        "document_id": "doc1",
        "chunk_id": "doc1-c000001",
        "page": 78,
        "quote": "Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022.",
        "reasoning_summary": "found",
        "currency": "USD",
        "fiscal_period": "FY2022",
        "company": "Apple",
        "metric": "total net revenues",
        "value_raw": "$18,500,342",
        "value_normalized": "18500342000",
        "scale": "thousands",
        "final_answer": 18500342000,
    }
    base.update(overrides)
    return NumberExtraction(**base)


def test_honest_extraction_passes():
    result = verify_extraction(number(), CHUNKS, "What was revenue in 2022 in USD?")
    assert result["passed"], result["issues"]


def test_fabricated_value_fails_against_quote():
    result = verify_extraction(number(value_raw="$999,999", value_normalized="999999000", final_answer=999999000), CHUNKS, "What was revenue?")
    assert not result["passed"]
    assert any("Raw value" in issue for issue in result["issues"])


def test_wrong_page_fails():
    result = verify_extraction(number(page=79), CHUNKS, "What was revenue?")
    assert not result["passed"]


def test_missing_currency_when_question_names_one_fails():
    result = verify_extraction(number(currency=None), CHUNKS, "What was revenue in 2022 in USD?")
    assert any("currency" in issue.lower() for issue in result["issues"])


def test_missing_period_when_question_has_year_fails():
    result = verify_extraction(number(fiscal_period=None), CHUNKS, "What was revenue in 2022?")
    assert any("fiscal period" in issue.lower() for issue in result["issues"])


def test_fy_period_matches_question_year():
    result = verify_extraction(number(), CHUNKS, "What was revenue in 2022?")
    assert result["passed"], result["issues"]


def test_scale_mismatch_fails():
    result = verify_extraction(number(value_normalized="18500342"), CHUNKS, "What was revenue?")
    assert any("scale" in issue for issue in result["issues"])


def test_final_answer_must_equal_normalized():
    result = verify_extraction(number(final_answer=18.5), CHUNKS, "What was revenue?")
    assert any("Final answer" in issue for issue in result["issues"])


def test_not_found_is_never_flagged():
    extraction = NumberExtraction(
        status="not_found",
        document_id="",
        chunk_id="",
        page=0,
        quote="",
        reasoning_summary="absent",
        metric="",
        final_answer="N/A",
    )
    assert verify_extraction(extraction, CHUNKS, "What was revenue?")["passed"]


def test_name_must_appear_in_quote():
    extraction = NameExtraction(
        status="answered",
        document_id="doc1",
        chunk_id="doc1-c000001",
        page=78,
        quote="Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022.",
        reasoning_summary="x",
        final_answer="Tim Cook",
    )
    assert not verify_extraction(extraction, CHUNKS, "Who was CEO?")["passed"]


def test_names_can_span_multiple_chunks():
    second = dict(CHUNK, chunk_id="doc1-c000002", text="Tim Cook was CEO. Luca Maestri was CFO.")
    extraction = NamesExtraction(
        status="answered",
        document_id="doc1",
        chunk_id="doc1-c000001",
        page=78,
        quote="Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022.",
        reasoning_summary="x",
        final_answer=["Tim Cook", "Luca Maestri"],
    )
    assert verify_extraction(extraction, CHUNKS + [second], "Who are the executives?")["passed"]


def test_names_empty_list_fails():
    extraction = NamesExtraction(
        status="answered",
        document_id="doc1",
        chunk_id="doc1-c000001",
        page=78,
        quote="Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022.",
        reasoning_summary="x",
        final_answer=[],
    )
    assert not verify_extraction(extraction, CHUNKS, "Who are the executives?")["passed"]


def test_boolean_with_currency_question_does_not_false_fail():
    extraction = BooleanExtraction(
        status="answered",
        document_id="doc1",
        chunk_id="doc1-c000001",
        page=78,
        quote="Total net revenues were $18,500,342 thousand for the fiscal year ended FY2022.",
        reasoning_summary="x",
        currency="USD",
        fiscal_period="FY2022",
        final_answer=True,
    )
    result = verify_extraction(extraction, CHUNKS, "Did revenue exceed USD 1 billion in 2022?")
    assert result["passed"], result["issues"]


def test_parse_decimal_handles_financial_formats():
    assert parse_decimal("1,234.5") == parse_decimal("1234.5")
    assert parse_decimal("(123)") == -123
    assert parse_decimal("$1.2 million") == parse_decimal("1.2")
    assert parse_decimal("USD 1,234") == 1234
    assert parse_decimal("abc") is None


def test_scale_factor_variants():
    assert scale_factor("thousands") == 1000
    assert scale_factor("$m") == 10**6
    assert scale_factor("in millions") == 10**6
    assert scale_factor("bn") == 10**9
    assert scale_factor("$000s") == 1000
    assert scale_factor("crore") == 10**7
    assert scale_factor("lakh") == 10**5
    assert scale_factor(None) == 1


def test_normalize_currency_aliases():
    assert normalize_currency("$") == "USD"
    assert normalize_currency("US dollars") == "USD"
    assert normalize_currency("eur") == "EUR"
    assert normalize_currency(None) is None
