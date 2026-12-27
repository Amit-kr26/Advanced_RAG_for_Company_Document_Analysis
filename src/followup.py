"""Turn a follow-up such as "and in 2022?" into a question that can be searched on its own."""

import logging
import re

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Only these cost a model call; a self-contained question goes straight through.
REFERS_BACK = re.compile(
    r"^\s*(and|also|what about|how about|same)\b|\b(it|its|they|their|them|that|those|the same|the year before)\b",
    re.IGNORECASE,
)

SYSTEM = (
    "Rewrite the latest question so it can be understood without the earlier ones: fill in the company, line item and year "
    "it refers back to. Change nothing else, and return it unchanged if it already stands alone. Do not answer it."
)


class Standalone(BaseModel):
    question: str


def standalone_question(llm, question, history):
    """(question to answer, token usage). Falls back to the question as asked."""
    if not history or not REFERS_BACK.search(question):
        return question, {}
    earlier = "\n".join(f"- {item}" for item in history)
    try:
        rewritten, usage = llm.extract(SYSTEM, f"Earlier questions:\n{earlier}\nLatest question: {question}", Standalone)
    except Exception:
        logger.warning("Could not rewrite a follow-up question", exc_info=True)
        return question, {}
    return rewritten.question.strip() or question, usage
