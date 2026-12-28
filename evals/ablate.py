"""Retrieval ablation over the golden set: which technique finds the gold page?

python -m evals.ablate --corpus-id <id> [--expansion]
"""

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

from evals.metrics import mrr_at_k, recall_at_k
from evals.run_eval import load_golden, select
from src.config import COLBERT_MODEL, Settings
from src.llm import LLMClient
from src.question_rules import named_documents
from src.retrieval import VectorRetriever
from src.retrieval.expand import decompose, multi_query_retrieve
from src.retrieval.rerank import ColbertReranker, CrossEncoderReranker
from src.store import CorpusStore

ROOT = Path(__file__).resolve().parents[1]
K = 5
CANDIDATES = 50


def ranked(retriever, hits):
    """Turn (score, chunk position) pairs into evidence keys."""
    return [{"document_id": retriever._document_for(i)["document_id"], "page": retriever.chunks[i]["page"]} for _score, i in hits]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--golden", default=str(ROOT / "evals" / "golden.jsonl"))
    parser.add_argument("--expansion", action="store_true", help="also measure query decomposition (calls the chat model)")
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument("--only", help="run a single variant by name")
    parser.add_argument("--out")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    settings = Settings.from_env(ROOT)
    store = CorpusStore(settings.data_dir)
    version = store.current_version(args.corpus_id)
    version_dir = store.version_dir(args.corpus_id, version)
    documents = store.load_manifest(args.corpus_id, version)["documents"]
    llm = LLMClient(settings)
    retriever = VectorRetriever(settings, version_dir / "vector_dbs", version_dir / "chunked", documents, llm)
    reranker = CrossEncoderReranker(settings)
    colbert = ColbertReranker(replace(settings, reranker_model=COLBERT_MODEL))
    by_company = {d["company"]: d["document_id"] for d in documents}

    def scope(q):
        return named_documents(q, documents)

    def dense(q):
        return ranked(retriever, retriever._dense_candidates(llm.embed_query(q), scope(q), K))

    def bm25(q):
        return ranked(retriever, retriever._bm25_candidates(q, scope(q), K))

    def unfiltered(q):
        return retriever.retrieve(q, top_n=K)

    def hybrid(q):
        return retriever.retrieve(q, top_n=K, document_ids=scope(q))

    def reranked(q):
        return reranker.rerank(q, retriever.retrieve(q, top_n=CANDIDATES, document_ids=scope(q)), K)

    def late(q):
        return colbert.rerank(q, retriever.retrieve(q, top_n=CANDIDATES, document_ids=scope(q)), K)

    def expanded(q):
        try:
            queries, _usage = decompose(llm, q)
        except Exception:
            logging.warning("Decomposition failed, searching the question only: %r", q)
            return hybrid(q)
        return multi_query_retrieve(retriever, [q, *queries], K, scope(q))

    variants = {
        "Hybrid, searching every report": unfiltered,
        "Dense only": dense,
        "BM25 only": bm25,
        "Hybrid (RRF)": hybrid,
        "Hybrid + cross-encoder": reranked,
        "Hybrid + ColBERT": late,
    }
    if args.only:
        variants = {name: search for name, search in variants.items() if name == args.only}
    if args.expansion:
        variants["Hybrid + query decomposition"] = expanded

    items = [item for item in select(load_golden(args.golden), args.split) if item.get("gold_pages") and not item.get("unanswerable")]
    rows = [f"| Retrieval ({len(items)} questions) | Hit@{K} | MRR@{K} | Seconds per query |", "|---|---|---|---|"]
    for name, search in variants.items():
        recalls, mrrs, started, failures = [], [], time.perf_counter(), 0
        for item in items:
            gold = [{"document_id": by_company[item["company"]], "page": page} for page in item["gold_pages"]]
            try:
                hits = search(item["question"])
            except Exception:
                logging.warning("%s failed on %r", name, item["question"], exc_info=True)
                hits, failures = [], failures + 1
            recalls.append(min(1.0, recall_at_k(hits, gold, K) * len(gold)))  # any gold page counts
            mrrs.append(mrr_at_k(hits, gold, K))
        seconds = (time.perf_counter() - started) / len(items)
        note = f" ({failures} failed)" if failures else ""
        rows.append(f"| {name}{note} | {sum(recalls) / len(recalls):.2f} | {sum(mrrs) / len(mrrs):.2f} | {seconds:.2f} |")
        print(rows[-1], flush=True)
    table = "\n".join(rows)
    print(json.dumps({"k": K}), table, sep="\n")
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
