"""Growth, ratios and differences: the model picks the figures, code does the arithmetic."""

import logging
from typing import Literal

from pydantic import BaseModel

from src.question_rules import _readable, add_usage, emit

logger = logging.getLogger(__name__)

PLANNER = (
    "Plan how to answer a question about company filings that may need arithmetic. "
    "Name the two figures to look up, each as a complete question naming the company, the line item and the fiscal year. "
    "operation: percent_change (first is the later year, second the earlier), percent_of (first as a percentage of second), "
    "ratio (first divided by second), difference (first minus second), "
    "or lookup when the filing reports the answer itself or no arithmetic is needed."
)


class CalculationPlan(BaseModel):
    operation: Literal["percent_change", "percent_of", "ratio", "difference", "lookup"]
    first: str = ""
    second: str = ""


def compute(operation, first, second):
    """(value, unit, formula), or a reason why the figures cannot be combined."""
    a, b = _readable(first), _readable(second)
    if operation == "difference":
        return first - second, "amount", f"{a} - {b}"
    if second == 0:
        return "the divisor is zero"
    if operation == "percent_change":
        if second < 0:
            return "growth from a negative figure has no meaningful percentage"
        return round((first - second) / second * 100, 2), "percent", f"({a} - {b}) / {b}"
    if operation == "percent_of":
        return round(first / second * 100, 2), "percent", f"{a} / {b}"
    return round(first / second, 4), "ratio", f"{a} / {b}"


class Calculation:
    def _calculation(self, question):
        emit("plan")
        try:
            plan, usage = self.llm.extract(PLANNER, f"Question: {question}", CalculationPlan)
        except Exception as exc:
            raise RuntimeError("Model extraction failed") from exc
        if plan.operation == "lookup" or not (plan.first.strip() and plan.second.strip()):
            result = self._single(question, "number")
            result["usage"] = add_usage(add_usage({}, result.get("usage")), usage)
            return result

        total = add_usage({}, usage)
        operands = []
        for operand_question in (plan.first, plan.second):
            operand = self._single(operand_question.strip(), "number")
            add_usage(total, operand.get("usage"))
            operands.append((operand_question.strip(), operand))

        result = {
            "schema": "calculation",
            "citations": [citation for _q, operand in operands for citation in operand["citations"]],
            "retrieval": [item for _q, operand in operands for item in operand.get("retrieval") or []],
            "usage": total,
            "comparative": None,
        }
        refused = {"status": "not_found", "final_answer": "N/A"}
        missing = [q for q, operand in operands if operand["status"] != "answered"]
        if missing:
            return result | refused | {
                "reasoning_summary": "No verified figure for: " + "; ".join(missing),
                "verification": {"passed": False, "issues": ["operand_not_verified"]},
            }
        first, second = (float(operand["final_answer"]) for _q, operand in operands)
        outcome = compute(plan.operation, first, second)
        if isinstance(outcome, str):
            return result | refused | {"reasoning_summary": outcome, "verification": {"passed": False, "issues": ["not_computable"]}}
        value, unit, formula = outcome
        return result | {
            "status": "answered",
            "final_answer": value,
            "reasoning_summary": f"Computed from two figures read from the filings: {formula}.",
            "verification": {"passed": True, "issues": []},
            "calculation": {
                "operation": plan.operation,
                "unit": unit,
                "operands": [{"question": q, "value": operand["final_answer"]} for q, operand in operands],
            },
        }
