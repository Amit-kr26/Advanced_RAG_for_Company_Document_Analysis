import json
import logging
import re
import shutil
from pathlib import Path

from src.facts import build_facts
from src.ingestion import VectorDBIngestor
from src.parsed_reports_merging import PageTextPreparation
from src.parsing.csv_tables import CsvTableParser
from src.parsing.docling_generic import DoclingParser
from src.pdf_parsing import _file_sha256
from src.retrieval.index_store import make_index_store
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
    return re.sub(r"(?:-[0-9a-f]{12}){1,2}(\.(?:pdf|csv|docx|html?))$", r"\1", str(filename), flags=re.IGNORECASE)


DOCLING_EXTENSIONS = (".pdf", ".docx", ".html", ".htm")
CSV_EXTENSIONS = (".csv",)


class Pipeline:
    def __init__(self, settings, llm_client=None):
        self.settings = settings
        self.llm_client = llm_client

    @staticmethod
    def _source_files(raw_dir):
        return sorted(path for path in Path(raw_dir).iterdir() if path.is_file())

    @staticmethod
    def _json_files(directory):
        return sorted(Path(directory).glob("*.json"))

    def build(self, version_dir, progress=None, parsed_from=None):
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
        source_files = self._source_files(raw_dir)
        if not source_files:
            raise ValueError(f"No files found in {raw_dir}")
        seen_hashes = {}
        unique_files = []
        for source_file in source_files:
            digest = _file_sha256(source_file)
            if digest in seen_hashes:
                logger.warning("Skipping duplicate file %s (identical to %s)", source_file.name, seen_hashes[digest])
                continue
            seen_hashes[digest] = source_file.name
            unique_files.append(source_file)
        source_files = unique_files
        docling_files = [path for path in source_files if path.suffix.lower() in DOCLING_EXTENSIONS]
        csv_files = [path for path in source_files if path.suffix.lower() in CSV_EXTENSIONS]
        unsupported = [path.name for path in source_files if path not in docling_files and path not in csv_files]
        if unsupported:
            raise ValueError(f"Unsupported file types: {unsupported}")
        for directory in (parsed_dir, merged_dir, chunked_dir, vector_dir):
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
        report("parsing")
        logger.info("Parsing %d documents (%d docling, %d csv)", len(source_files), len(docling_files), len(csv_files))
        if parsed_from is not None:
            shutil.copytree(parsed_from, parsed_dir, dirs_exist_ok=True)
            docling_files, csv_files = [], []
        if docling_files:
            DoclingParser(workers=self.settings.parse_workers, batch_size=self.settings.parse_batch_size).parse(docling_files, parsed_dir)
        if csv_files:
            CsvTableParser().parse(csv_files, parsed_dir)
        parsed_files = self._json_files(parsed_dir)
        if len(parsed_files) != len(source_files):
            raise RuntimeError(f"Parsed {len(parsed_files)} of {len(source_files)} files")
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
            with open(chunked_file, encoding="utf-8") as handle:
                report_data = json.load(handle)
            metainfo = report_data.get("metainfo") or {}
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
        build_facts(parsed_dir, documents, facts_path, merged_dir=merged_dir)
        report("embedding")
        logger.info("Embedding %d chunked reports", len(documents))
        written = VectorDBIngestor(self.settings, llm_client=self.llm_client).process_reports(chunked_dir, vector_dir, documents)
        indexed_ids = set(written)
        indexed_documents = [doc for doc in documents if doc["document_id"] in indexed_ids]
        if not indexed_documents:
            raise RuntimeError("No documents could be indexed (all reports produced no chunks)")
        if len(indexed_documents) != len(documents):
            skipped = [doc["filename"] for doc in documents if doc["document_id"] not in indexed_ids]
            logger.warning("Skipped %d document(s) with no chunks: %s", len(skipped), skipped)
        index_store = make_index_store(self.settings, vector_dir)
        try:
            for document in indexed_documents:
                stored = index_store.open(document["document_id"])
                if stored.count != stored.chunk_count:
                    raise RuntimeError(f"Index/chunk count mismatch for document {document['document_id']}")
        finally:
            close = getattr(index_store, "close", None)
            if close is not None:
                close()
        ids_count = len(list(vector_dir.glob("*.ids.json")))
        if ids_count != len(indexed_documents):
            raise RuntimeError("Vector ingestion output does not match indexed document count")
        return indexed_documents
