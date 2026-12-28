from evals.metrics import (
    citation_hit,
    exact_match,
    mrr_at_k,
    parse_number,
    recall_at_k,
    summarize,
    to_markdown,
    to_retrieval_markdown,
)


def test_parse_number_formats():
    assert parse_number("1,234") == parse_number("1234")
    assert parse_number("(56)") == -56
    assert parse_number("$2.5") == parse_number("2.5")
    assert parse_number(True) is None
    assert parse_number("abc") is None


def test_exact_match_numbers_and_tolerance():
    assert exact_match(42, 42)
    assert exact_match("42.0", 42)
    assert exact_match("1,234", 1234)
    assert exact_match(101, 100, tolerance=0.02)
    assert not exact_match(101, 100, tolerance=0.001)
    assert not exact_match("Acme", "Acme Corp")


def test_exact_match_lists_are_order_insensitive():
    assert exact_match(["b", "a"], ["a", "b"])
    assert not exact_match(["a"], ["a", "b"])


def test_citation_hit():
    citations = [{"page": 3}, {"page": 9}]
    assert citation_hit(citations, [9]) is True
    assert citation_hit(citations, [7]) is False
    assert citation_hit(citations, []) is None
    assert citation_hit([], [3]) is False


def test_summarize_and_markdown():
    records = [
        {"schema": "number", "status": "answered", "predicted": 100, "gold": 100, "citations": [{"page": 2}], "gold_pages": [2], "latency_s": 1.0},
        {"schema": "number", "status": "answered", "predicted": 5, "gold": 7, "citations": [{"page": 4}], "gold_pages": [2], "latency_s": 3.0},
        {"schema": "number", "status": "not_found", "predicted": "N/A", "gold": "N/A", "unanswerable": True, "latency_s": 2.0},
        {"schema": "comparative", "status": "partial", "predicted": "Acme", "gold": "Acme", "latency_s": 4.0},
    ]
    summary = summarize(records)
    number = summary["number"]
    assert number["total"] == 3
    assert number["accuracy"] == 0.5
    assert number["abstention_accuracy"] == 1.0
    assert number["citation_accuracy"] == 0.5
    assert number["p50_latency_s"] == 2.0
    assert summary["comparative"]["accuracy"] == 1.0
    table = to_markdown(summary)
    assert table.startswith("| Schema")
    assert "| number |" in table


def test_recall_and_mrr():
    gold = [{"document_id": "d1", "page": 5}, {"document_id": "d2", "page": 9}]
    retrieved = [
        {"document_id": "d3", "page": 1},
        {"document_id": "d2", "page": 9},
        {"document_id": "d1", "page": 5},
    ]
    assert recall_at_k(retrieved, gold, k=10) == 1.0
    assert recall_at_k(retrieved, gold, k=1) == 0.0
    assert mrr_at_k(retrieved, gold, k=10) == 0.5
    assert recall_at_k(retrieved, gold, k=0) == 0.0
    assert recall_at_k([], []) is None


def test_summarize_includes_retrieval_metrics():
    records = [
        {
            "schema": "number",
            "status": "answered",
            "predicted": 1,
            "gold": 1,
            "retrieved": [{"document_id": "d1", "page": 3}],
            "gold_evidence": [{"document_id": "d1", "page": 3}],
        }
    ]
    summary = summarize(records)
    assert summary["number"]["recall_at_k"] == 1.0
    assert summary["number"]["mrr_at_k"] == 1.0
    assert "Recall@k" in to_retrieval_markdown(summary)


def test_summarize_skips_retrieval_when_not_measured():
    records = [
        {"schema": "number", "status": "answered", "predicted": 1, "gold": 1, "retrieved": None, "gold_evidence": [{"document_id": "d1", "page": 3}]},
        {"schema": "number", "status": "answered", "predicted": 1, "gold": 1, "retrieved": [], "gold_evidence": [{"document_id": "d1", "page": 3}], "k": -5},
    ]
    summary = summarize(records)
    assert summary["number"]["recall_at_k"] == 0.0
