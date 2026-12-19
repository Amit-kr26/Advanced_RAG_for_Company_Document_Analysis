import json
import logging
import re
import shutil
from pathlib import Path

import faiss

from src.facts import build_facts
from src.ingestion import VectorDBIngestor
from src.parsed_reports_merging import PageTextPreparation
from src.parsing.pdf import PdfParser
from src.pdf_parsing import _file_sha256
from src.text_splitter import TextSplitter

logger = logging.getLogger(__name__)

YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")
HEX12_PATTERN = re.compile(r"^[0-9a-f]{12}$")


def derive_company_year(filename):
    stem = Path(filename).stem.replace("_", " ")
    stem = re.sub(r"-[0-9a-f]{12}(?:-[0-9a-f]{12})?\s*$", "", stem)
    fy_matches = re.findall(r"(?i)\bfy[-\s]*((?:19|20)\d{2})\b", stem)
    plain_matches = YEAR_PATTERN.findall(stem)
    candidates = [int(value) for value in fy_matches + plain_matches]
    year = candidates[-1] if candidates else None
    company = re.sub(r"(?i)\bfy[-\s]*(?:19|20)\d{2}\b", " ", stem)
    company = YEAR_PATTERN.sub("", company)
    company = re.sub(r"[^A-Za-z0-9 ]+", " ", company)
    words = [word for word in company.split() if word.lower() != "fy" and not HEX12_PATTERN.match(word.lower())]
    company = " ".join(words).strip(" _-")
    return company or None, year


def display_filename(filename):
    return re.sub(r"-[0-9a-f]{12}(?:-[0-9a-f]{12})?\.pdf$", ".pdf", str(filename), flags=re.IGNORECASE)


class Pipeline:
    def __init__(self, settings):
        self.settings = settings

    @staticmethod
    def _pdf_files(raw_dir):
        return sorted(path for path in Path(raw_dir).iterdir() if path.is_file() and path.suffix.lower() == ".pdf")

    @staticmethod
    def _json_files(directory):
        return sorted(Path(directory).glob("*.json"))

    def build(self, version_dir, progress=None):
        def report(stage):
            if progress is not None:
                progress(stage)
        version_dir = Path(version_dir)
        raw_dir = version_dir / "raw"
        parsed_dir = version_dir / "parsed"
        merged_dir = version_dir / "merged"
        chunked_dir = version_dir / "chunked"
        vector_dir = version_dir / "vector_dbs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        pdf_files = self._pdf_files(raw_dir)
        if not pdf_files:
            raise ValueError(f"No PDF files found in {raw_dir}")
        seen_hashes = {}
        unique_pdf_files = []
        for pdf_file in pdf_files:
            digest = _file_sha256(pdf_file)
            if digest in seen_hashes:
                logger.warning("Skipping duplicate PDF %s (identical to %s)", pdf_file.name, seen_hashes[digest])
                continue
            seen_hashes[digest] = pdf_file.name
            unique_pdf_files.append(pdf_file)
        pdf_files = unique_pdf_files
        for directory in (parsed_dir, merged_dir, chunked_dir, vector_dir):
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
        report("parsing")
        logger.info("Parsing %d PDFs", len(pdf_files))
        parser = PdfParser(workers=self.settings.parse_workers, batch_size=self.settings.parse_batch_size)
        parser.parse(pdf_files, parsed_dir)
        parsed_files = self._json_files(parsed_dir)
        if len(parsed_files) != len(pdf_files):
            raise RuntimeError(f"Parsed {len(parsed_files)} of {len(pdf_files)} PDFs")
        report("merging")
        logger.info("Merging %d parsed reports", len(parsed_files))
        PageTextPreparation().process_reports(reports_dir=parsed_dir, output_dir=merged_dir)
        merged_files = self._json_files(merged_dir)
        if len(merged_files) != len(parsed_files):
            raise RuntimeError(f"Merged {len(merged_files)} of {len(parsed_files)} parsed reports")
        report("chunking")
        logger.info("Chunking %d merged reports", len(merged_files))
        splitter = TextSplitter(
            chunk_size=self.settings.chunk_size_tokens,
            chunk_overlap=self.settings.chunk_overlap_tokens,
            encoding_name=self.settings.tokenizer_encoding,
        )
        splitter.split_all_reports(merged_dir, chunked_dir)
        chunked_files = self._json_files(chunked_dir)
        if len(chunked_files) != len(merged_files):
            raise RuntimeError(f"Chunked {len(chunked_files)} of {len(merged_files)} merged reports")
        documents = []
        for chunked_file in chunked_files:
            with open(chunked_file, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            metainfo = report.get("metainfo") or {}
            filename = display_filename(metainfo.get("source_filename") or chunked_file.name)
            company, year = derive_company_year(filename)
            documents.append(
                {
                    "document_id": chunked_file.stem,
                    "filename": filename,
                    "sha256": metainfo.get("sha256", ""),
                    "company": company,
                    "year": year,
                    "pages": metainfo.get("pages_amount"),
                }
            )
        facts_path = version_dir / "facts.db"
        facts_count = build_facts(parsed_dir, documents, facts_path)
        if facts_count < 0:
            raise RuntimeError("Fact extraction failed")
        report("embedding")
        logger.info("Embedding %d chunked reports", len(documents))
        written = VectorDBIngestor(self.settings).process_reports(chunked_dir, vector_dir, documents)
        indexed_ids = {path.stem for path in written}
        indexed_documents = [doc for doc in documents if doc["document_id"] in indexed_ids]
        if not indexed_documents:
            raise RuntimeError("No documents could be indexed (all reports produced no chunks)")
        if len(indexed_documents) != len(documents):
            skipped = [doc["filename"] for doc in documents if doc["document_id"] not in indexed_ids]
            logger.warning("Skipped %d document(s) with no chunks: %s", len(skipped), skipped)
        for document in indexed_documents:
            document_id = document["document_id"]
            with open(vector_dir / f"{document_id}.ids.json", "r", encoding="utf-8") as handle:
                ids_manifest = json.load(handle)
            index = faiss.read_index(str(vector_dir / f"{document_id}.faiss"))
            if int(index.ntotal) != int(ids_manifest.get("chunk_count") or -1):
                raise RuntimeError(f"Index/chunk count mismatch for document {document_id}")
        faiss_count = len(list(vector_dir.glob("*.faiss")))
        ids_count = len(list(vector_dir.glob("*.ids.json")))
        if faiss_count != len(indexed_documents) or ids_count != len(indexed_documents):
            raise RuntimeError("Vector ingestion output does not match indexed document count")
        return indexed_documents
