import json
import logging
import re
import shutil
from pathlib import Path

from src.ingestion import VectorDBIngestor
from src.parsed_reports_merging import PageTextPreparation
from src.pdf_parsing import PDFParser
from src.text_splitter import TextSplitter

logger = logging.getLogger(__name__)

YEAR_PATTERN = re.compile(r"\b((?:19|20)\d{2})\b")
HEX12_PATTERN = re.compile(r"^[0-9a-f]{12}$")


def derive_company_year(filename):
    stem = Path(filename).stem.replace("_", " ")
    stem = re.sub(r"-[0-9a-f]{12}(?:-[0-9a-f]{12})?\s*$", "", stem)
    match = YEAR_PATTERN.search(stem)
    year = int(match.group(0)) if match else None
    company = YEAR_PATTERN.sub("", stem)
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
        for directory in (parsed_dir, merged_dir, chunked_dir, vector_dir):
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
        pdf_files = self._pdf_files(raw_dir)
        if not pdf_files:
            raise ValueError(f"No PDF files found in {raw_dir}")
        report("parsing")
        logger.info("Parsing %d PDFs", len(pdf_files))
        parser = PDFParser(output_dir=parsed_dir)
        parser.parse_and_export_parallel(
            input_doc_paths=pdf_files,
            optimal_workers=self.settings.parse_workers,
            chunk_size=self.settings.parse_batch_size,
        )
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
        report("embedding")
        logger.info("Embedding %d chunked reports", len(documents))
        written = VectorDBIngestor(self.settings).process_reports(chunked_dir, vector_dir, documents)
        faiss_count = len(list(vector_dir.glob("*.faiss")))
        ids_count = len(list(vector_dir.glob("*.ids.json")))
        if len(written) != len(documents) or faiss_count != len(documents) or ids_count != len(documents):
            raise RuntimeError("Vector ingestion output does not match document count")
        return documents
