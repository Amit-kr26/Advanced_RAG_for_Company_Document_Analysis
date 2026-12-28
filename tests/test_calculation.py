from src.calculation import CalculationPlan, compute
from src.questions_processing import QuestionsProcessor, infer_schema


def test_arithmetic_and_refusals():
    assert compute("percent_change", 110.0, 100.0)[:2] == (10.0, "percent")
    assert compute("percent_of", 25.0, 200.0)[0] == 12.5
    assert compute("difference", 5.0, 8.0)[:2] == (-3.0, "amount")
    assert isinstance(compute("percent_change", 5.0, -1.0), str)
    assert isinstance(compute("ratio", 5.0, 0.0), str)


def test_routing():
    assert infer_schema("What was Apple's revenue growth in 2023?") == "calculation"
    assert infer_schema("R&D as a percentage of revenue at Tesla in 2023?") == "calculation"
    assert infer_schema("What were Apple's basic earnings per share of common stock?") == "number"
    assert infer_schema("How much share-based compensation did Apple record?") == "number"


def test_calculation_refuses_when_an_operand_is_not_verified(settings):
    class Planner:
        def extract(self, system, user, schema):
            return CalculationPlan(operation="percent_change", first="a", second="b"), {"total_tokens": 1}

    processor = QuestionsProcessor(settings, type("R", (), {"documents": []})(), llm_client=Planner())
    answers = iter([
        {"status": "answered", "final_answer": 2, "citations": [], "usage": {}},
        {"status": "not_found", "final_answer": "N/A", "citations": [], "usage": {}},
    ])
    processor._single = lambda question, kind: next(answers)
    result = processor._calculation("growth?")
    assert result["status"] == "not_found" and result["verification"]["issues"] == ["operand_not_verified"]
