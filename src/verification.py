import re
from decimal import Decimal, InvalidOperation

CURRENCY_PATTERN = re.compile(r"\b(USD|EUR|GBP|INR|JPY|CHF|CAD|AUD|CNY|HKD)\b", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")
FY2_PATTERN = re.compile(r"\bFY\s*'?(\d{2})\b", re.IGNORECASE)
SCALE_WORDS = ("trillions?", "billions?", "millions?", "thousands?", "hundreds?")
CURRENCY_WORDS = (
    "usd", "eur", "gbp", "inr", "jpy", "chf", "cad", "aud", "cny", "hkd",
    "dollars?", "euros?", "pounds?", "yen", "rupees?", "francs?",
)
CURRENCY_ALIASES = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "us dollars": "USD",
    "us dollar": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "american dollars": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "british pounds": "GBP",
    "₹": "INR",
    "inr": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "¥": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
    "chf": "CHF",
    "cad": "CAD",
    "aud": "AUD",
    "cny": "CNY",
    "hkd": "HKD",
}


def normalize_text(value):
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_currency(value):
    if value is None:
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    if key in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[key]
    compact = re.sub(r"\s+", " ", key)
    if compact in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[compact]
    upper = key.upper()
    if re.fullmatch(r"[A-Z]{3}", upper):
        return upper
    tokens = [CURRENCY_ALIASES.get(token, token.upper()) for token in compact.split() if token]
    for token in tokens:
        if re.fullmatch(r"[A-Z]{3}", token):
            return token
    return upper


def parse_decimal(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    lowered = text.lower()
    for word in SCALE_WORDS + CURRENCY_WORDS:
        lowered = re.sub(rf"\b{word}\b", " ", lowered)
    lowered = lowered.replace(",", "").replace("%", "")
    for symbol in ("$", "€", "£", "¥", "₹"):
        lowered = lowered.replace(symbol, "")
    lowered = lowered.strip().strip(".")
    if not lowered:
        return None
    try:
        value = Decimal(lowered)
    except InvalidOperation:
        return None
    return -value if negative else value


def scale_factor(scale):
    if not scale:
        return Decimal(1)
    text = str(scale).strip().lower()
    compact = re.sub(r"\s+", "", text)
    if "crore" in text:
        return Decimal(10) ** 7
    if "lakh" in text:
        return Decimal(10) ** 5
    if "trillion" in text or compact in ("$tn", "tn", "$trillion", "trillions"):
        return Decimal(10) ** 12
    if "billion" in text or compact in ("$bn", "bn", "$b", "billions"):
        return Decimal(10) ** 9
    if "million" in text or compact in ("$m", "m", "$mn", "mn", "millions"):
        return Decimal(10) ** 6
    if "thousand" in text or compact in ("$000s", "000s", "thousands", "$k", "k"):
        return Decimal(10) ** 3
    if "hundred" in text:
        return Decimal(100)
    return Decimal(1)


UNSCALED_LABEL = re.compile(r"per\s+(?:\w+\s+)?share|\beps\b|%|percent|\bratios?\b|\brate\b|employees|headcount", re.IGNORECASE)
PER_SHARE = re.compile(r"per\s+(?:\w+\s+)?share|\beps\b", re.IGNORECASE)
SHARE_COUNT_LABEL = re.compile(r"\bshares?\b", re.IGNORECASE)


def apply_scale(extraction, chunks, question=""):
    """Do the unit arithmetic in code: models copy figures well and multiply them badly."""
    raw = str(getattr(extraction, "value_raw", None) or "")
    figure = re.search(r"\d[\d,]*(?:\.\d+)?", raw)
    if getattr(extraction, "status", None) != "answered" or figure is None:
        return
    value = parse_decimal(raw)
    if value is None:  # "approximately 161,000" or "14.72 GWh": keep the figure only
        raw = figure.group()
        value = parse_decimal(raw)
        extraction.value_raw = raw
    metric = str(getattr(extraction, "metric", None) or "")
    # A unit word right after the figure wins. Otherwise only a table cell may take a unit,
    # from the model or the page caption: a count in prose stays as written.
    written = f"{raw} {extraction.quote}"
    word = re.search(re.escape(figure.group()) + r"(?:\.0+)?\s*(thousand|million|billion|trillion)s?\b", written, re.IGNORECASE)
    scale = word.group(1).lower() if word else None
    if not scale:
        cited = next((chunk for chunk in chunks if chunk.get("chunk_id") == extraction.chunk_id), {})
        lines = str(cited.get("text", "")).splitlines()
        if "%" not in raw and any("|" in line and figure.group() in line for line in lines):
            scale = extraction.scale or (None if SHARE_COUNT_LABEL.search(metric) else cited.get("units"))
    # The model often names a per-share figure just "Basic", so the question counts too.
    if UNSCALED_LABEL.search(metric) or PER_SHARE.search(question) or "%" in raw:
        scale = None
    spent = re.search(r"\b(expenses?|costs?|expenditures?|payments?|(re)?purchases?)\b", metric, re.IGNORECASE)
    if value < 0 and spent and not re.search(r"\bbenefit", f"{metric} {extraction.quote}", re.IGNORECASE):
        # Statements print money going out in parentheses; the amount spent is still positive.
        value, raw = -value, raw.strip("()- ")
        extraction.value_raw = raw
    if not extraction.currency:
        symbol = re.search(r"[$€£₹¥]", f"{raw} {extraction.quote}")
        extraction.currency = symbol.group() if symbol else None
    normalized = value * scale_factor(scale)
    extraction.scale = scale
    extraction.value_normalized = format(normalized, "f")
    extraction.final_answer = float(normalized)


def question_slots(question):
    text = str(question or "")
    years = set(YEAR_PATTERN.findall(text))
    return {
        "currencies": {match.upper() for match in CURRENCY_PATTERN.findall(text)},
        "years": years,
    }


def _period_years(period):
    text = str(period or "")
    years = set(re.findall(r"(?<![0-9])((?:19|20)\d{2})(?![0-9])", text))
    for match in FY2_PATTERN.findall(text):
        years.add(str(2000 + int(match)))
    return years


def _quote_supported(quote, chunk_text):
    quote_tokens = normalize_text(quote).split()
    chunk_tokens = normalize_text(chunk_text).split()
    if not quote_tokens or not chunk_tokens:
        return False
    if len(quote_tokens) > len(chunk_tokens):
        window_overlap = len(set(quote_tokens) & set(chunk_tokens)) / len(set(quote_tokens))
        return window_overlap >= 0.95
    width = len(quote_tokens)
    threshold = 0.85
    for start in range(0, len(chunk_tokens) - width + 1):
        window = chunk_tokens[start:start + width]
        matches = sum(1 for expected, actual in zip(quote_tokens, window) if expected == actual)
        if matches / width >= threshold:
            return True
    return False


def verify_extraction(extraction, retrieved_chunks, question):
    issues = []
    if getattr(extraction, "status", None) != "answered":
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
    if extraction_page is not None and cited_page is not None and int(extraction_page) != int(cited_page):
        issues.append("Cited page does not match the cited chunk page")
    quote = getattr(extraction, "quote", "") or ""
    if not _quote_supported(quote, cited.get("text", "")):
        issues.append("Quote is not supported by the cited chunk")
    slots = question_slots(question)
    currency = normalize_currency(getattr(extraction, "currency", None))
    if slots["currencies"]:
        if currency is None:
            issues.append("Extraction does not state a currency although the question specifies one")
        elif currency not in slots["currencies"]:
            issues.append(f"Currency {currency} does not match the question currency")
    fiscal_period = getattr(extraction, "fiscal_period", None)
    if slots["years"]:
        if not fiscal_period and getattr(extraction, "value_raw", None) is not None:
            issues.append("Extraction does not state a fiscal period although the question specifies a year")
        elif fiscal_period:
            period_years = _period_years(fiscal_period)
            if not period_years:
                issues.append(f"Fiscal period {fiscal_period} does not state a year")
            elif not (period_years & slots["years"]):
                issues.append(f"Fiscal period {fiscal_period} does not match the question year")
    scale = getattr(extraction, "scale", None)
    if scale and scale_factor(scale) != 1:
        evidence = f"{quote} {cited.get('text', '')} {cited.get('units') or ''}"
        stated = re.findall(r"thousand|million|billion|trillion|lakh|crore|\$000|\b[mbk]n?\b", evidence, re.IGNORECASE)
        if scale_factor(scale) not in {scale_factor(found) for found in stated}:
            issues.append(f"Scale {scale} is not stated in the evidence")
    value_raw = getattr(extraction, "value_raw", None)
    value_normalized = getattr(extraction, "value_normalized", None)
    final_answer = getattr(extraction, "final_answer", None)
    if hasattr(extraction, "value_raw"):
        if value_raw is None or str(value_raw).strip() == "":
            issues.append("Answered numeric extraction is missing value_raw")
        if value_normalized is None or str(value_normalized).strip() == "":
            issues.append("Answered numeric extraction is missing value_normalized")
    if value_raw is not None and value_normalized is not None:
        raw_decimal = parse_decimal(value_raw)
        normalized_decimal = parse_decimal(value_normalized)
        if raw_decimal is None or normalized_decimal is None:
            issues.append("Raw or normalized value is not numeric")
        elif raw_decimal * scale_factor(getattr(extraction, "scale", None)) != normalized_decimal:
            issues.append("Normalized value does not equal raw value times stated scale")
        raw_compact = re.sub(r"[^0-9]", "", str(value_raw))
        quote_compact = re.sub(r"[^0-9]", "", str(quote))
        if len(raw_compact) >= 2 and raw_compact not in quote_compact:
            issues.append("Raw value does not appear in the quote")
        if isinstance(final_answer, (int, float)) and not isinstance(final_answer, bool):
            final_decimal = parse_decimal(final_answer)
            if final_decimal is not None and normalized_decimal is not None and final_decimal != normalized_decimal:
                issues.append("Final answer does not equal the normalized value")
    if isinstance(final_answer, str) and final_answer != "N/A":
        if normalize_text(final_answer) not in normalize_text(quote):
            issues.append("Named answer does not appear in the quote")
    if isinstance(final_answer, list):
        if not final_answer:
            issues.append("Answered list extraction is empty")
        chunk_texts = [normalize_text(chunk.get("text", "")) for chunk in retrieved_chunks]
        quote_norm = normalize_text(quote)
        for item in final_answer:
            item_norm = normalize_text(item)
            if not item_norm:
                issues.append("Listed answer contains an empty name")
                break
            if item_norm not in quote_norm and not any(item_norm in text for text in chunk_texts):
                issues.append(f"Listed answer {item!r} does not appear in the retrieved evidence")
                break
    return {"passed": not issues, "issues": issues}
