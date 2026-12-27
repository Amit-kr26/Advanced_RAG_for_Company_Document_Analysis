from decimal import Decimal, InvalidOperation


def parse_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "").replace("(", "-").replace(")", "")
    if not text:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def exact_match(predicted, gold, tolerance=0.0):
    if isinstance(gold, list) or isinstance(predicted, list):
        if not isinstance(gold, list) or not isinstance(predicted, list):
            return False
        normalized_pred = sorted(str(item).strip().lower() for item in predicted)
        normalized_gold = sorted(str(item).strip().lower() for item in gold)
        return normalized_pred == normalized_gold
    if predicted == gold:
        return True
    pred_num = parse_number(predicted)
    gold_num = parse_number(gold)
    if pred_num is None or gold_num is None:
        if isinstance(predicted, str) and isinstance(gold, str):
            return predicted.strip().lower() == gold.strip().lower()
        return False
    if tolerance == 0.0 or gold_num == 0:
        return pred_num == gold_num
    return abs(pred_num - gold_num) / abs(gold_num) <= Decimal(str(tolerance))


def is_correct(record):
    golds = [record.get("gold"), *record.get("aliases", [])]
    return any(exact_match(record.get("predicted"), gold, record.get("tolerance", 0.0)) for gold in golds)


def outcome_table(records):
    """Right, wrong and refused per answering route. A wrong answer costs far more than a refusal."""
    counts = {}
    for record in records:
        answered = record.get("status") in ("answered", "partial")
        if record.get("unanswerable"):
            column = 3 if answered else 4
        elif answered:
            column = 0 if is_correct(record) else 1
        else:
            column = 2
        counts.setdefault(record.get("path") or "rag", [0] * 5)[column] += 1
    total = [sum(column) for column in zip(*counts.values(), strict=True)] or [0] * 5
    lines = ["| Route | Correct | Wrong | Refused | Answered the unanswerable | Refused the unanswerable |", "|---|---|---|---|---|---|"]
    lines += [f"| {name} | " + " | ".join(map(str, row)) + " |" for name, row in [*sorted(counts.items()), ("all", total)]]
    return "\n".join(lines)


def citation_hit(citations, gold_pages):
    if not gold_pages:
        return None
    cited_pages = set()
    for citation in citations or []:
        page = citation.get("page") if isinstance(citation, dict) else None
        if isinstance(page, int):
            cited_pages.add(page)
    gold = set()
    for page in gold_pages:
        try:
            gold.add(int(page))
        except (TypeError, ValueError):
            continue
    return bool(cited_pages & gold)


def evidence_key(item):
    document_id = str(item.get("document_id") or "")
    page = item.get("page")
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = None
    return (document_id, page)


def recall_at_k(retrieved, gold, k=10):
    gold_keys = {evidence_key(item) for item in gold}
    if not gold_keys:
        return None
    retrieved_keys = {evidence_key(item) for item in (retrieved or [])[:k]}
    return len(gold_keys & retrieved_keys) / len(gold_keys)


def mrr_at_k(retrieved, gold, k=10):
    gold_keys = {evidence_key(item) for item in gold}
    if not gold_keys:
        return None
    for rank, item in enumerate((retrieved or [])[:k], start=1):
        if evidence_key(item) in gold_keys:
            return 1.0 / rank
    return 0.0


def _validated_k(record):
    k = record.get("k", 10)
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        return 10
    return k


def summarize(records):
    by_schema = {}
    for record in records:
        schema = record.get("schema") or "auto"
        stats = by_schema.setdefault(
            schema,
            {
                "total": 0,
                "answered": 0,
                "correct": 0,
                "abstention_correct": 0,
                "abstention_total": 0,
                "citation_hits": 0,
                "citation_total": 0,
                "latencies": [],
                "recalls": [],
                "mrrs": [],
            },
        )
        stats["total"] += 1
        status = record.get("status")
        if status in ("answered", "partial"):
            stats["answered"] += 1
        if record.get("unanswerable"):
            stats["abstention_total"] += 1
            if status == "not_found":
                stats["abstention_correct"] += 1
        else:
            if is_correct(record):
                stats["correct"] += 1
        hit = citation_hit(record.get("citations"), record.get("gold_pages"))
        if hit is not None:
            stats["citation_total"] += 1
            if hit:
                stats["citation_hits"] += 1
        if isinstance(record.get("latency_s"), (int, float)):
            stats["latencies"].append(float(record["latency_s"]))
        gold_evidence = record.get("gold_evidence")
        if gold_evidence and record.get("retrieved") is not None:
            k = _validated_k(record)
            recall = recall_at_k(record.get("retrieved"), gold_evidence, k)
            mrr = mrr_at_k(record.get("retrieved"), gold_evidence, k)
            if recall is not None:
                stats["recalls"].append(recall)
                stats["mrrs"].append(mrr)
    summary = {}
    for schema, stats in by_schema.items():
        answerable = stats["total"] - stats["abstention_total"]
        latencies = sorted(stats["latencies"])
        p50 = latencies[len(latencies) // 2] if latencies else None
        summary[schema] = {
            "total": stats["total"],
            "answerable": answerable,
            "answered_rate": stats["answered"] / stats["total"] if stats["total"] else 0.0,
            "accuracy": stats["correct"] / answerable if answerable else None,
            "abstention_accuracy": stats["abstention_correct"] / stats["abstention_total"] if stats["abstention_total"] else None,
            "citation_accuracy": stats["citation_hits"] / stats["citation_total"] if stats["citation_total"] else None,
            "p50_latency_s": p50,
            "recall_at_k": sum(stats["recalls"]) / len(stats["recalls"]) if stats["recalls"] else None,
            "mrr_at_k": sum(stats["mrrs"]) / len(stats["mrrs"]) if stats["mrrs"] else None,
        }
    return summary


def to_markdown(summary):
    lines = [
        "| Schema | Total | Answerable | Answered rate | Accuracy | Abstention acc. | Citation acc. | p50 latency (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for schema, stats in summary.items():
        def fmt(value, pattern="{:.2f}"):
            return "-" if value is None else pattern.format(value)

        lines.append(
            "| {schema} | {total} | {answerable} | {answered} | {accuracy} | {abstention} | {citation} | {latency} |".format(
                schema=schema,
                total=stats["total"],
                answerable=stats["answerable"],
                answered=fmt(stats["answered_rate"]),
                accuracy=fmt(stats["accuracy"]),
                abstention=fmt(stats["abstention_accuracy"]),
                citation=fmt(stats["citation_accuracy"]),
                latency=fmt(stats["p50_latency_s"]),
            )
        )
    return "\n".join(lines)


def to_retrieval_markdown(summary):
    rows = {schema: stats for schema, stats in summary.items() if stats.get("recall_at_k") is not None}
    if not rows:
        return ""
    lines = [
        "| Schema | Recall@k | MRR@k |",
        "|---|---|---|",
    ]
    for schema, stats in rows.items():
        lines.append("| {schema} | {recall:.2f} | {mrr:.2f} |".format(schema=schema, recall=stats["recall_at_k"], mrr=stats["mrr_at_k"] or 0.0))
    return "\n".join(lines)
