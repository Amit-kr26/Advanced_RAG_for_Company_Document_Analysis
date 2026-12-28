import json
import logging
import os
from pathlib import Path

import numpy as np

from src.contextual import add_context
from src.llm import LLMClient
from src.retrieval.index_store import make_index_writer

logger = logging.getLogger(__name__)


def safe_document_stem(value):
    stem = Path(str(value or "")).name
    stem = Path(stem).stem
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in stem).strip("_")
    return cleaned[:80] or "document"


class VectorDBIngestor:
    def __init__(self, settings, llm_client=None, index_writer=None):
        self.settings = settings
        self.llm = llm_client if llm_client is not None else LLMClient(settings)
        self.index_writer = index_writer

    def _embed_chunks(self, chunks, document_meta):
        embed_texts = []
        for chunk in chunks:
            prefix_parts = []
            if document_meta.get("company"):
                prefix_parts.append(str(document_meta["company"]))
            if document_meta.get("year"):
                prefix_parts.append(f"FY{document_meta['year']}")
            if chunk.get("context_prefix"):
                prefix_parts.append(str(chunk["context_prefix"]))
            prefix = " | ".join(prefix_parts)
            body = chunk.get("embed_text") or chunk["text"]
            if chunk.get("context"):
                body = f"{chunk['context']}\n{body}"
            embed_texts.append(f"{prefix}\n{body}" if prefix else body)
        return self.llm.embed_texts(embed_texts)

    def process_reports(self, chunked_dir, vector_dir, documents):
        chunked_dir = Path(chunked_dir)
        vector_dir = Path(vector_dir)
        if not chunked_dir.exists():
            raise ValueError(f"Chunked reports directory does not exist: {chunked_dir}")
        documents_by_id = {}
        for document in documents:
            documents_by_id[document["document_id"]] = document
        report_paths = sorted(chunked_dir.glob("*.json"))
        if not report_paths:
            raise ValueError(f"No chunked reports found in {chunked_dir}")
        vector_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for report_path in report_paths:
            document_id = report_path.stem
            document_meta = documents_by_id.get(document_id)
            if document_meta is None:
                raise ValueError(f"No document metadata for chunked report {report_path.name}")
            with open(report_path, encoding="utf-8") as handle:
                report_data = json.load(handle)
            content = report_data.get("content") or {}
            chunks = content.get("chunks") or []
            if not chunks:
                logger.warning("Skipping report %s with no chunks", report_path.name)
                continue
            for chunk in chunks:
                if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                    raise ValueError(f"Report {report_path.name} contains an empty or malformed chunk")
                if not chunk.get("id"):
                    raise ValueError(f"Report {report_path.name} contains a chunk without an id")
            chunk_ids = [chunk["id"] for chunk in chunks]
            if len(set(chunk_ids)) != len(chunk_ids):
                raise ValueError(f"Report {report_path.name} contains duplicate chunk ids")
            if self.settings.contextual_retrieval:
                add_context(self.llm, chunks, document_meta.get("filename") or document_id)
                tmp_report = report_path.with_name(f".{report_path.name}.tmp")
                tmp_report.write_text(json.dumps(report_data, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_report, report_path)
            embeddings = self._embed_chunks(chunks, document_meta)
            if len(embeddings) != len(chunks):
                raise RuntimeError("Embedding count does not match chunk count for " + report_path.name)
            array = np.array(embeddings, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(chunks):
                raise RuntimeError("Embeddings must be a 2D array aligned with chunks for " + report_path.name)
            if not np.isfinite(array).all():
                raise RuntimeError("Embeddings contain non-finite values for " + report_path.name)
            if (np.linalg.norm(array, axis=1) <= 0).any():
                raise RuntimeError("Embeddings contain zero vectors for " + report_path.name)
            ids_manifest = {
                "document_id": document_id,
                "chunk_ids": chunk_ids,
                "embedding_model": self.settings.embedding_model,
                "embedding_dimensions": int(array.shape[1]),
                "chunk_count": len(chunks),
            }
            ids_tmp = vector_dir / f".{document_id}.ids.json.tmp"
            ids_final = vector_dir / f"{document_id}.ids.json"
            with open(ids_tmp, "w", encoding="utf-8") as handle:
                json.dump(ids_manifest, handle, indent=2, ensure_ascii=False)
            os.replace(ids_tmp, ids_final)
            writer = self.index_writer if self.index_writer is not None else make_index_writer(self.settings, vector_dir)
            writer.write(document_id, array, chunk_ids)
            written.append(document_id)
            logger.info("Indexed %s with %d chunks", report_path.name, len(chunks))
        return written
