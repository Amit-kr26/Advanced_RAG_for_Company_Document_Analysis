"""Per-answer metrics in SQLite (no question or document text is stored)."""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS answers (
    ts REAL NOT NULL, corpus_id TEXT, schema TEXT, status TEXT, path TEXT,
    latency_ms REAL, stages TEXT, input_tokens INTEGER, output_tokens INTEGER,
    verified INTEGER, cached INTEGER, corrected INTEGER
)"""
WINDOW = 1000


def _percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


class MetricsStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def record(self, result, latency_ms, stages):
        usage = result.get("usage") or {}
        row = (
            time.time(),
            result.get("corpus_id"),
            result.get("schema"),
            result.get("status"),
            result.get("path") or "rag",
            latency_ms,
            json.dumps(stages),
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
            int(bool((result.get("verification") or {}).get("passed"))),
            int(bool(result.get("cached"))),
            int(bool(result.get("corrected"))),
        )
        with closing(self._connect()) as connection, connection:
            connection.execute("INSERT INTO answers VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)

    def summary(self, recent=50):
        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row
            rows = [dict(row) for row in connection.execute("SELECT * FROM answers ORDER BY ts DESC LIMIT ?", (WINDOW,))]
        total = len(rows)
        latencies = [row["latency_ms"] for row in rows if not row["cached"]]
        by_status, by_path, stage_totals = {}, {}, {}
        for row in rows:
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
            by_path[row["path"]] = by_path.get(row["path"], 0) + 1
            for name, milliseconds in json.loads(row.pop("stages") or "{}").items():
                stage_totals.setdefault(name, []).append(milliseconds)
        return {
            "total": total,
            "verified_rate": sum(row["verified"] for row in rows) / total if total else 0.0,
            "cache_rate": sum(row["cached"] for row in rows) / total if total else 0.0,
            "p50_latency_ms": _percentile(latencies, 0.5),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "by_status": by_status,
            "by_path": by_path,
            "stage_ms": {name: sum(values) / len(values) for name, values in stage_totals.items()},
            "recent": rows[:recent],
        }
