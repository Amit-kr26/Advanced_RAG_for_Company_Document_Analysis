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


# Rows of the overview table, with the names different filers use for each.
ROWS = {
    "Revenue": ("total net sales", "total revenue", "total revenues"),
    "Gross margin": ("gross margin",),
    "Operating income": ("operating income", "income from operations"),
    "Net income": ("net income",),
    "Total assets": ("total assets",),
}


def example_questions(settings, version_dir, documents):
    """Figures the table lookup can answer, plus a few questions that need the model."""
    retriever = type("Listing", (), {"documents": documents})()
    processor = QuestionsProcessor(settings, retriever, llm_client=object(), facts_db=version_dir / "facts.db")
    examples = []
    for document in documents:
        company, year = document["company"], document["year"]
        for row, names in ROWS.items():
            for name in names:
                question = f"What was {company} {name} in {year}?"
                answer = processor._facts_lookup(question)
                # Money only: a "gross margin" of 72.7 is a percentage, not a figure for this table.
                if answer and abs(answer["final_answer"]) >= 1_000_000:
                    examples.append({"question": question, "instant": True, "company": company, "row": row, "value": answer["final_answer"]})
                    break
    names = [document["company"] for document in documents]
    year = documents[0]["year"]
    slower = [
        f"Who is the independent auditor of {names[0]}?",
        f'Which company had higher total revenue in {year}, "{names[0]}" or "{names[-1]}"?',
        f"What was {names[0]}'s revenue growth in {year}, as a percentage?",
        f"How many employees did {names[-1]} have worldwide?",
    ]
    return examples + [{"question": question, "instant": False} for question in slower]


def refresh_examples(settings, store, corpus):
    """Cheap to redo, so an existing demo picks up new example questions without a rebuild."""
    version = corpus["version"]
    manifest = store.load_manifest(corpus["corpus_id"], version)
    manifest["examples"] = example_questions(settings, store.version_dir(corpus["corpus_id"], version), corpus["documents"])
    store.write_manifest(corpus["corpus_id"], version, manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed", type=Path, help="directory of already parsed JSON reports")
    parser.add_argument("--force", action="store_true", help="build again even if a demo collection exists")
    args = parser.parse_args()
    settings = Settings.from_env(ROOT)
    store = CorpusStore(settings.data_dir)
    existing = next((corpus for corpus in store.list_corpora() if corpus["examples"]), None)
    if existing and not args.force:
        refresh_examples(settings, store, existing)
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
