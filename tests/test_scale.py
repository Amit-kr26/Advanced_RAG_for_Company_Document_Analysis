from types import SimpleNamespace

from src.question_rules import _metric_key
from src.schemas import NumberExtraction
from src.verification import apply_scale, normalize_currency


def extract(**values):
    base = dict(status="answered", document_id="d", chunk_id="c", page=1, quote="", metric="total revenues",
                reasoning_summary="", currency=None, fiscal_period="2023", company=None, value_raw="", value_normalized="0",
                scale=None, final_answer=0)
    return NumberExtraction(**{**base, **values})


def test_scale_is_applied_by_code_from_model_text_or_page_caption():
    stated = extract(value_raw="97.0", value_normalized="97.0", scale="billion", quote="net income was $97.0 billion")
    apply_scale(stated, [])
    assert stated.final_answer == 97_000_000_000

    table = [{"chunk_id": "c", "units": "millions", "text": "| Total revenues | $ 96,773 |"}]
    cell = extract(value_raw="$ 96,773", quote="$ 96,773")
    apply_scale(cell, table)
    assert cell.final_answer == 96_773_000_000
    assert cell.currency == "$"  # read from the quote when the model leaves it empty

    # A count in prose keeps its value even if the model copies the page's "millions" onto it.
    prose = extract(value_raw="1,808,581", scale="millions", metric="vehicles delivered", quote="delivered 1,808,581 vehicles")
    apply_scale(prose, [{"chunk_id": "c", "units": "millions", "text": "In 2023 we delivered 1,808,581 vehicles."}])
    assert prose.final_answer == 1_808_581

    for untouched in (extract(value_raw="0.94", metric="dividends per share"), extract(value_raw="140,473", metric="employees")):
        apply_scale(untouched, [{"chunk_id": "c", "units": "millions", "text": "| x | 0.94 | 140,473 |"}])
        assert untouched.value_normalized in ("0.94", "140473")


def test_company_specific_names_for_one_metric_compare_as_equal():
    assert _metric_key("Total net sales") == _metric_key("Total revenues")
    assert _metric_key("Total automotive revenues") != _metric_key("Total revenues")


def test_spelled_out_dollars_match_the_symbol():
    assert normalize_currency("Dollars") == normalize_currency("$") == "USD"


def test_wordy_figures_and_parenthesised_costs_are_read_correctly():
    wordy = extract(value_raw="approximately 161,000", metric="employees")
    apply_scale(wordy, [])
    assert wordy.final_answer == 161000 and wordy.value_raw == "161,000"

    cost = extract(value_raw="(29,915)", metric="research and development expense", quote="(29,915)")
    apply_scale(cost, [{"chunk_id": "c", "units": "millions", "text": "| Research and development expense | (29,915) |"}])
    assert cost.final_answer == 29_915_000_000


def test_per_share_figures_and_tax_benefits_keep_their_value_and_sign():
    chunks = [{"chunk_id": "c", "text": "| Basic | $ 4.73 |\n| Provision for (benefit from) income taxes | (5,001) |", "units": "millions"}]

    def extraction(metric, raw, quote):
        return SimpleNamespace(
            status="answered", metric=metric, value_raw=raw, quote=quote, chunk_id="c", scale="millions", currency="USD"
        )

    eps = extraction("Basic", "4.73", "| Basic | $ 4.73 |")
    apply_scale(eps, chunks, "What was basic EPS?")
    assert eps.final_answer == 4.73
    tax = extraction("income tax expense", "(5,001)", "Provision for (benefit from) income taxes | (5,001)")
    apply_scale(tax, chunks, "What was the income tax expense?")
    assert tax.final_answer == -5_001_000_000
    capex = extraction("capital expenditures", "(5,001)", "Purchases of property | (5,001)")
    apply_scale(capex, chunks, "What were capital expenditures?")
    assert capex.final_answer == 5_001_000_000
