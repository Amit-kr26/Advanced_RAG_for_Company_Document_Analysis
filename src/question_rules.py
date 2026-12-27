"""Question classification, wording rules and per-question progress reporting."""

import re
from contextvars import ContextVar

from src.schemas import (
    BooleanExtraction,
    NameExtraction,
    NamesExtraction,
    NumberExtraction,
)
from src.verification import parse_decimal

SCHEMA_BY_KIND = {
    "number": NumberExtraction,
    "name": NameExtraction,
    "names": NamesExtraction,
    "boolean": BooleanExtraction,
}
VALID_SCHEMAS = set(SCHEMA_BY_KIND) | {"comparative", "calculation", "auto", "agent"}

MIN_DIRECTION_WORDS = ("lowest", "smallest", "least", "minimum", "fewest", "lower", "less", "smaller")
MAX_DIRECTION_WORDS = ("highest", "largest", "maximum", "greatest", "more", "higher", "bigger", "most")
SUPERLATIVE_WORDS = ("lowest", "smallest", "least", "minimum", "fewest", "highest", "largest", "maximum", "greatest", "most")
BOOLEAN_STARTERS = ("did", "does", "is", "are", "was", "were", "has", "have", "had", "can", "could", "will", "would")

# Question words that need not appear in a table's row or column label.
FILLER_WORDS = frozenset(
    "a about amount an and are as at by company did do does during end figure financial fiscal for from fy had has have how "
    "in is it its many me much of on please report reported s show tell than that the their there this to total value was "
    "were what when which year usd eur gbp inr jpy chf cad aud cny hkd dollars euros pounds rupees yen".split()
)
USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")
# Per-question state: tokens spent outside the answering call, and the decomposed queries.
_CALL: ContextVar = ContextVar("call", default=None)


def _spent():
    state = _CALL.get()
    return None if state is None else state["usage"]


def emit(stage, detail=""):
    """Report pipeline progress to the caller of process_question, if it asked."""
    state = _CALL.get()
    if state is not None and state["on_event"] is not None:
        state["on_event"](stage, detail)


def add_usage(total, usage):
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + int((usage or {}).get(key) or 0)
    return total


def quoted_strings(question):
    found = re.findall(r'"([^"]+)"', question)
    found.extend(re.findall(r"“([^”]+)”", question))
    return [item.strip() for item in found if item.strip()]


def _has_word(lowered, words):
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words)


# Wording that usually asks for arithmetic. The planner can still answer with a plain lookup.
CALCULATION = re.compile(
    r"\b(growth|grew|grow|percent(age)? (change|of)|as a (percent(age)?|share) of|(?<!per )(share|fraction|proportion) of|"
    r"ratio|margin percentage|by what percent(age)?|increase[ds]? (from|by|between)|decrease[ds]? (from|by|between)|"
    r"change[ds]? (from|between)|difference between|how much (more|less))\b"
)


def infer_schema(question):
    text = str(question or "").strip()
    lowered = re.sub(r"\b(most recent(ly)?|at least|at most)\b", " ", text.lower())
    quoted = quoted_strings(text)
    has_direction = _has_word(lowered, MIN_DIRECTION_WORDS + MAX_DIRECTION_WORDS)
    has_superlative = _has_word(lowered, SUPERLATIVE_WORDS)
    has_comparison_marker = _has_word(lowered, ("than", "between", "among", "versus", "compared", "compare", "comparison"))
    wants_list = bool(re.match(r"(can you\s+|please\s+)?list\b", lowered)) or bool(re.search(r"\blist\s+(the|all|those)\b", lowered)) or "names of" in lowered
    if wants_list:
        return "names"
    if not lowered.startswith("which ") and CALCULATION.search(lowered):
        return "calculation"
    if has_superlative:
        return "comparative"
    if has_direction and has_comparison_marker:
        return "comparative"
    if len(quoted) >= 2 and has_direction:
        return "comparative"
    if _has_word(lowered, ("compare", "comparison")):
        return "comparative"
    first_word = re.split(r"\s+", lowered)[0].strip("?.,") if lowered else ""
    if first_word in BOOLEAN_STARTERS:
        return "boolean"
    if lowered.startswith("who are"):
        return "names"
    if lowered.startswith(("who ", "where ", "when ", "which ")) or "name of" in lowered:
        return "name"
    return "number"


def _normalize_label(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


# Different companies name the same line item differently; only exact synonyms belong here.
METRIC_SYNONYMS = {
    **dict.fromkeys(("revenue", "revenues", "total revenue", "total revenues", "net sales", "total net sales", "total sales"), "revenue"),
    **dict.fromkeys(("net income", "net earnings", "net profit"), "net income"),
}


def _metric_key(metric):
    label = _normalize_label(metric)
    return METRIC_SYNONYMS.get(label, label)


def _readable(value):
    """383300000000.0 -> 383,300,000,000; anything that is not a number is left alone."""
    number = parse_decimal(value)
    if number is None:
        return value
    return f"{int(number):,}" if number == number.to_integral_value() else f"{number:,f}"


def named_documents(question, documents):
    """Ids of the documents whose company the question names, or None to search everything."""
    words = f" {_normalize_label(question)} "
    named = {
        document["document_id"]
        for document in documents
        if (label := _normalize_label(document.get("company"))) and f" {label} " in words
    }
    return sorted(named) or None
