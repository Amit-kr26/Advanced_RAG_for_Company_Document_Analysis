import re
from decimal import Decimal, InvalidOperation

CURRENCY_PATTERN = re.compile(r"\b(USD|EUR|GBP|INR|JPY|CHF|CAD|AUD|CNY|HKD)\b", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")


def normalize_text(value):
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_decimal(raw):
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "").replace("%", "").strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    for symbol in ("$", "€", "£", "¥"):
        text = text.replace(symbol, "")
    text = text.strip()
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return -value if negative else value


def scale_factor(scale):
    if not scale:
        return Decimal(1)
    text = str(scale).lower()
    if "trillion" in text:
        return Decimal(10) ** 12
    if "billion" in text:
        return Decimal(10) ** 9
    if "million" in text:
        return Decimal(10) ** 6
    if "thousand" in text:
        return Decimal(10) ** 3
    if "hundred" in text:
        return Decimal(100)
    return Decimal(1)


def question_slots(question):
    text = str(question or "")
    return {
        "currencies": {match.upper() for match in CURRENCY_PATTERN.findall(text)},
        "years": set(YEAR_PATTERN.findall(text)),
    }


def _quote_supported(quote, chunk_text):
    normalized_quote = normalize_text(quote)
    normalized_chunk = normalize_text(chunk_text)
    if not normalized_quote:
        return False
    if normalized_quote in normalized_chunk:
        return True
    quote_tokens = set(normalized_quote.split())
    chunk_tokens = set(normalized_chunk.split())
    if not quote_tokens:
        return False
    return len(quote_tokens & chunk_tokens) / len(quote_tokens) >= 0.85


def verify_extraction(extraction, retrieved_chunks, question):
    issues = []
    status = getattr(extraction, "status", None)
    if status != "answered":
        return {"passed": True, "issues": []}
    chunk_id = getattr(extraction, "chunk_id", None)
    document_id = getattr(extraction, "document_id", None)
    cited = None
    for chunk in retrieved_chunks:
        if chunk.get("chunk_id") == chunk_id and chunk.get("document_id") == document_id:
            cited = chunk
            break
    if cited is None:
        issues.append(f"Cited chunk {chunk_id} of document {document_id} was not retrieved")
        return {"passed": False, "issues": issues}
    extraction_page = getattr(extraction, "page", None)
    cited_page = cited.get("page")
    if extraction_page is None or cited_page is None or int(extraction_page) != int(cited_page):
        issues.append("Cited page does not match the cited chunk page")
    if not _quote_supported(getattr(extraction, "quote", ""), cited.get("text", "")):
        issues.append("Quote is not supported by the cited chunk")
    chunk_compact = re.sub(r"[^0-9]", "", str(cited.get("text", "")))
    quote_compact = re.sub(r"[^0-9]", "", str(getattr(extraction, "quote", "")))
    value_raw = getattr(extraction, "value_raw", None)
    if value_raw is not None:
        raw_compact = re.sub(r"[^0-9]", "", str(value_raw))
        if len(raw_compact) >= 2 and raw_compact not in chunk_compact and raw_compact not in quote_compact:
            issues.append("Raw value does not appear in the cited chunk")
    final_answer = getattr(extraction, "final_answer", None)
    if isinstance(final_answer, str) and final_answer != "N/A":
        if normalize_text(final_answer) not in normalize_text(cited.get("text", "")):
            issues.append("Named answer does not appear in the cited chunk")
    if isinstance(final_answer, list):
        normalized_chunk = normalize_text(cited.get("text", ""))
        for item in final_answer:
            if normalize_text(item) not in normalized_chunk:
                issues.append(f"Listed answer {item!r} does not appear in the cited chunk")
                break
    slots = question_slots(question)
    currency = getattr(extraction, "currency", None)
    if slots["currencies"] and not currency:
        issues.append("Extraction does not state a currency although the question specifies one")
    elif slots["currencies"] and currency.upper() not in slots["currencies"]:
        issues.append(f"Currency {currency} does not match the question currency")
    fiscal_period = getattr(extraction, "fiscal_period", None)
    if slots["years"] and not fiscal_period and getattr(extraction, "value_raw", None) is not None:
        issues.append("Extraction does not state a fiscal period although the question specifies a year")
    elif slots["years"] and fiscal_period:
        years_in_period = set(YEAR_PATTERN.findall(str(fiscal_period)))
        if years_in_period and not (years_in_period & slots["years"]):
            issues.append(f"Fiscal period {fiscal_period} does not match the question year")
    value_raw = getattr(extraction, "value_raw", None)
    value_normalized = getattr(extraction, "value_normalized", None)
    if value_raw is not None and value_normalized is not None:
        raw_decimal = parse_decimal(value_raw)
        normalized_decimal = parse_decimal(value_normalized)
        if raw_decimal is None or normalized_decimal is None:
            issues.append("Raw or normalized value is not numeric")
        elif raw_decimal * scale_factor(getattr(extraction, "scale", None)) != normalized_decimal:
            issues.append("Normalized value does not equal raw value times stated scale")
    return {"passed": not issues, "issues": issues}
