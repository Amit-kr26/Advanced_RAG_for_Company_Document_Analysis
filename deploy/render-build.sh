#!/usr/bin/env sh
# Build step for a read-only demo on a small server: no parsing libraries, a prebuilt collection.
set -eu

command -v uv >/dev/null || pip install uv
uv sync --frozen --no-group parsing --no-group dev

(cd frontend && npm ci --no-audit --no-fund && npm run build)

mkdir -p data
# The index lives on its own branch to keep it out of the code history; the reports come from their publishers.
curl -sSfL "https://raw.githubusercontent.com/Amit-kr26/Advanced_RAG_for_Company_Document_Analysis/demo-data/demo-collection.tar.gz" | tar -xzf - -C data
uv run --no-sync python -m evals.fetch_docs
uv run --no-sync python -c "
import json, pathlib, shutil
for manifest in pathlib.Path('data/corpora').glob('*/v*/manifest.json'):
    raw = manifest.parent / 'raw'
    raw.mkdir(exist_ok=True)
    for doc in json.loads(manifest.read_text())['documents']:
        shutil.copy(pathlib.Path('data/eval_docs') / doc['filename'], raw / (doc['document_id'] + '.pdf'))
"

# Fetch the embedding model now so the first question does not wait for it.
uv run --no-sync python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='data/models')"
