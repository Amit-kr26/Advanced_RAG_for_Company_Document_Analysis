"""Build a corpus from data/eval_docs and print its id. Reuses parsed JSON when given, since parsing is slow."""

import argparse
import shutil
from pathlib import Path

from src.config import Settings
from src.pdf_parsing import _file_sha256
from src.pipeline import Pipeline
from src.store import CorpusStore

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsed", type=Path, help="directory of already parsed JSON reports")
    args = parser.parse_args()
    settings = Settings.from_env(ROOT)
    store = CorpusStore(settings.data_dir)
    corpus_id = store.new_corpus_id()
    version_dir = store.version_dir(corpus_id, 1)
    store.write_manifest(corpus_id, 1, CorpusStore.new_manifest(corpus_id, 1, "eval", settings.public_snapshot()))
    (version_dir / "raw").mkdir(parents=True, exist_ok=True)
    for source in sorted((ROOT / "data" / "eval_docs").glob("*.pdf")):
        # Same naming as uploads: the content hash links a citation back to its file.
        shutil.copy2(source, version_dir / "raw" / f"{source.stem}-{_file_sha256(source)[:12]}.pdf")
    documents = Pipeline(settings).build(version_dir, parsed_from=args.parsed)
    manifest = store.load_manifest(corpus_id, 1)
    manifest.update(documents=documents, status="ready", stage="ready")
    store.write_manifest(corpus_id, 1, manifest)
    store.publish(corpus_id, 1)
    print(corpus_id)


if __name__ == "__main__":
    main()
