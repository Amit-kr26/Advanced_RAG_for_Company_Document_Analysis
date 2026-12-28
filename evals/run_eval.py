import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.metrics import (
    is_correct,
    outcome_table,
    summarize,
    to_markdown,
    to_retrieval_markdown,
)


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


def select(items, split=None, sample=None):
    """One split of the set, optionally thinned to an evenly spaced sample that is the same every run."""
    if split:
        items = [item for item in items if item.get("split") == split]
    if sample and sample < len(items):
        items = [items[index * len(items) // sample] for index in range(sample)]
    return items


def ask(client, args, payload):
    """One question, retrying provider errors. Latency covers the last attempt only."""
    for attempt in range(args.retries + 1):
        started = time.monotonic()
        try:
            response = client.post(f"/api/v1/corpora/{args.corpus_id}/questions", json=payload)
            status, body = response.status_code, response.json() if response.status_code == 200 else {}
        except httpx.HTTPError as exc:
            status, body = type(exc).__name__, {}
        latency = time.monotonic() - started
        if status == 200 or attempt == args.retries:
            return status, body, latency
        time.sleep(15 * (attempt + 1))


def run(args):
    golden = select(load_golden(args.golden), args.split, args.sample)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    records = []
    log = Path(args.out).with_suffix(".records.jsonl") if args.out else None
    if log:
        log.unlink(missing_ok=True)
    with httpx.Client(base_url=args.base_url.rstrip("/"), headers=headers, timeout=args.timeout) as client:
        def fetch(item):
            return item, ask(client, args, {"question": item["question"], "schema": item.get("schema", "auto")})

        pool = ThreadPoolExecutor(max_workers=args.concurrency)
        for done in as_completed([pool.submit(fetch, item) for item in golden]):
            item, (status, body, latency) = done.result()
            record = {
                "question": item["question"],
                "schema": body.get("schema") or item.get("schema", "auto"),
                "status": body.get("status") if status == 200 else f"failed_{status}",
                "path": body.get("path") or "rag",
                "predicted": body.get("final_answer"),
                "gold": item["gold_answer"],
                "aliases": item.get("aliases") or [],
                "gold_pages": item.get("gold_pages"),
                "unanswerable": bool(item.get("unanswerable")),
                "tolerance": item.get("tolerance", 0.0),
                "citations": body.get("citations") or [],
                "retrieved": None if body.get("path") == "facts_sql" else body.get("retrieval"),
                "gold_evidence": item.get("gold_evidence") or [],
                "k": item.get("k", 10),
                "latency_s": None if body.get("cached") or status != 200 else latency,
            }
            records.append(record)
            if log:
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({key: record[key] for key in ("question", "status", "path", "predicted", "gold", "latency_s")}) + "\n")
            print(f"[{len(records)}/{len(golden)}] {str(record['status']):>18} {item['question'][:60]!r}", file=sys.stderr, flush=True)
        pool.shutdown()
    failed = [record for record in records if record["status"].startswith("failed_")]
    records = [record for record in records if record not in failed]
    print(f"{len(failed)} of {len(golden)} questions failed (provider or transport); excluded from the table below")
    summary = summarize(records)
    table = f"{outcome_table(records)}\n\n{to_markdown(summary)}"
    print(table)
    retrieval_table = to_retrieval_markdown(summary)
    if retrieval_table:
        print()
        print(retrieval_table)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        def outcome(record):
            if record.get("unanswerable"):
                return "refused" if record["status"] == "not_found" else str(record["status"])
            if record["status"] in ("answered", "partial"):
                return "correct" if is_correct(record) else "WRONG"
            return str(record["status"])

        rows = "\n".join(
            f"| {r['question']} | {r['gold']} | {r['predicted']} | {outcome(r)} |" for r in records + failed
        )
        details = f"| Question | Expected | Got | Outcome |\n|---|---|---|---|\n{rows}"
        retrieval_section = f"\n{retrieval_table}\n" if retrieval_table else ""
        out.write_text(f"# Evaluation results\n\n{len(golden)} questions, {len(failed)} failed on provider errors and are excluded.\n\n{table}\n{retrieval_section}\n## Per question\n\n{details}\n", encoding="utf-8")
        print(f"wrote {out}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Run a golden-set evaluation against a running server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--golden", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--split", choices=("dev", "test"), help="only this split of the question set")
    parser.add_argument("--sample", type=int, help="an evenly spaced subset of this size")
    parser.add_argument("--out", default=None)
    parser.add_argument("--concurrency", type=int, default=1, help="questions in flight at once")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--retries", type=int, default=3, help="retries on rate limit or provider errors")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
