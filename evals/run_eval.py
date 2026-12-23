import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.metrics import exact_match, summarize, to_markdown, to_retrieval_markdown


def load_golden(path):
    items = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from None
            for required in ("question", "gold_answer"):
                if required not in item:
                    raise SystemExit(f"{path}:{line_number}: missing {required!r}")
            items.append(item)
    if not items:
        raise SystemExit(f"{path}: no golden items found")
    return items


def run(args):
    golden = load_golden(args.golden)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    records = []
    with httpx.Client(base_url=args.base_url.rstrip("/"), headers=headers, timeout=args.timeout) as client:
        for item in golden:
            payload = {"question": item["question"], "schema": item.get("schema", "auto")}
            started = time.monotonic()
            for attempt in range(args.retries + 1):
                response = client.post(f"/api/v1/corpora/{args.corpus_id}/questions", json=payload)
                if response.status_code not in (429, 502) or attempt == args.retries:
                    break
                time.sleep(15 * (attempt + 1))
            latency = time.monotonic() - started
            if response.status_code != 200:
                records.append(
                    {
                        "question": item["question"],
                        "schema": item.get("schema", "auto"),
                        "status": f"http_{response.status_code}",
                        "predicted": None,
                        "gold": item["gold_answer"],
                        "gold_pages": item.get("gold_pages"),
                        "unanswerable": bool(item.get("unanswerable")),
                        "tolerance": item.get("tolerance", 0.0),
                        "citations": [],
                        "retrieved": None,
                        "gold_evidence": item.get("gold_evidence") or [],
                        "k": item.get("k", 10),
                        "latency_s": latency,
                    }
                )
                continue
            body = response.json()
            records.append(
                {
                    "question": item["question"],
                    "schema": body.get("schema") or item.get("schema", "auto"),
                    "status": body.get("status"),
                    "predicted": body.get("final_answer"),
                    "gold": item["gold_answer"],
                    "gold_pages": item.get("gold_pages"),
                    "unanswerable": bool(item.get("unanswerable")),
                    "tolerance": item.get("tolerance", 0.0),
                    "citations": body.get("citations") or [],
                    "retrieved": None if body.get("path") == "facts_sql" else (body.get("retrieval") or []),
                    "gold_evidence": item.get("gold_evidence") or [],
                    "k": item.get("k", 10),
                    "latency_s": latency,
                }
            )
            print(f"[{len(records)}/{len(golden)}] {str(body.get('status')):>14} {item['question'][:60]!r}", file=sys.stderr)
    summary = summarize(records)
    table = to_markdown(summary)
    print(table)
    retrieval_table = to_retrieval_markdown(summary)
    if retrieval_table:
        print()
        print(retrieval_table)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        wrong = [
            record
            for record in records
            if not record.get("unanswerable")
            and record.get("status") in ("answered", "partial")
            and not exact_match(record.get("predicted"), record.get("gold"), record.get("tolerance", 0.0))
        ]
        details = "\n".join(
            f"- {record['question']} -> predicted {record['predicted']!r}, gold {record['gold']!r}" for record in wrong[:20]
        )
        retrieval_section = f"\n{retrieval_table}\n" if retrieval_table else ""
        out.write_text(f"# Evaluation results\n\n{table}\n{retrieval_section}\n## Sample of answering items\n\n{details}\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Run a golden-set evaluation against a running server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--retries", type=int, default=3, help="retries on rate limit or provider errors")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
