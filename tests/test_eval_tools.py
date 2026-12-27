from evals.metrics import outcome_table
from evals.run_eval import select


def test_outcome_table_separates_wrong_answers_from_refusals():
    records = [
        {"status": "answered", "path": "rag", "predicted": 1, "gold": 2},
        {"status": "not_found", "path": "rag", "predicted": "N/A", "gold": 2},
        {"status": "answered", "path": "facts_sql", "predicted": 2, "gold": 2},
    ]
    assert outcome_table(records).splitlines()[-1] == "| all | 1 | 1 | 1 | 0 | 0 |"


def test_sample_is_stable_and_respects_the_split():
    items = [{"split": "dev", "n": n} for n in range(10)] + [{"split": "test", "n": 99}]
    assert [item["n"] for item in select(items, "dev", 5)] == [0, 2, 4, 6, 8]
