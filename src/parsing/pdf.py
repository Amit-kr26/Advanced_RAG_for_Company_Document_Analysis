import logging
from pathlib import Path

from src.pdf_parsing import PDFParser

logger = logging.getLogger(__name__)


class PdfParser:
    name = "docling-pdf"

    def __init__(self, workers=1, batch_size=1):
        self.workers = workers
        self.batch_size = batch_size

    def parse(self, input_paths, output_dir):
        input_paths = sorted(Path(path) for path in input_paths)
        output_dir = Path(output_dir)
        parser = PDFParser(output_dir=output_dir)
        parser.parse_and_export_parallel(
            input_doc_paths=input_paths,
            optimal_workers=self.workers,
            chunk_size=self.batch_size,
        )
        return sorted(output_dir.glob("*.json"))
