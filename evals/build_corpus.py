"""Seed the demo collection: fetch the public filings, build one corpus from them and print its id."""

import argparse
import shutil
from pathlib import Path

from evals import fetch_docs
from src.config import Settings
from src.pdf_parsing import _file_sha256
from src.pipeline import Pipeline
from src.questions_processing import QuestionsProcessor
from src.store import CorpusStore

ROOT = Path(__file__).resolve().parents[1]


# Line items people ask about. The ones the table lookup can answer become one-click examples.
LINE_ITEMS = (
    "total net sales", "total revenue", "total revenues", "net income", "operating income",
    "income from operations", "total assets", "gross margin",
)


def example_questions(settings, version_dir, documents, per_company=2):
    retriever = type("Listing", (), {"documents": documents})()
    processor = QuestionsProcessor(settings, retriever, llm_client=object(), facts_db=version_dir / "facts.db")
    instant = []
    for document in documents:
        candidates = (f"What was {document['company']} {item} in {document['year']}?" for item in LINE_ITEMS)
        instant += [question for question in candidates if processor._facts_lookup(question)][:per_company]
    first, second = documents[0], documents[-1]
    slower = [
        f"Who is the independent auditor of {first['company']}?",
        f'Which company had higher total revenue in {first["year"]}, "{first["company"]}" or "{second["company"]}"?',
    ]
    return [{"question": q, "instant": True} for q in instant] + [{"question": q, "instant": False} for q in slower]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed", type=Path, help="directory of already parsed JSON reports")
    parser.add_argument("--force", action="store_true", help="build again even if a demo collection exists")
    args = parser.parse_args()
    settings = Settings.from_env(ROOT)
    store = CorpusStore(settings.data_dir)
    existing = next((corpus for corpus in store.list_corpora() if corpus["examples"]), None)
    if existing and not args.force:
        print(existing["corpus_id"])
        return
    fetch_docs.main()
    corpus_id = store.new_corpus_id()
    version_dir = store.version_dir(corpus_id, 1)
    store.write_manifest(corpus_id, 1, CorpusStore.new_manifest(corpus_id, 1, "eval", settings.public_snapshot()))
    (version_dir / "raw").mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / "data" / "eval_docs").glob("*.pdf")):
        # Same naming as uploads: the content hash links a citation back to its file.
        shutil.copy2(source, version_dir / "raw" / f"{source.stem}-{_file_sha256(source)[:12]}.pdf")
    documents = Pipeline(settings).build(version_dir, parsed_from=args.parsed)
    manifest = store.load_manifest(corpus_id, 1)
    manifest.update(
        documents=documents, status="ready", stage="ready", examples=example_questions(settings, version_dir, documents)
    )
    store.write_manifest(corpus_id, 1, manifest)
    store.publish(corpus_id, 1)
    print(corpus_id)


if __name__ == "__main__":
    main()
