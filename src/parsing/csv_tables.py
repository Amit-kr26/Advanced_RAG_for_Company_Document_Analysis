import csv
import json
from pathlib import Path

from tabulate import tabulate

from src.pdf_parsing import _file_sha256, _safe_stem


class CsvTableParser:
    name = "csv"

    def parse(self, input_paths, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for path in sorted(Path(item) for item in input_paths):
            digest = _file_sha256(path)
            document_id = f"{_safe_stem(path.stem)}-{digest[:12]}"
            with open(path, "r", encoding="utf-8-sig", newline="") as handle:
                rows = [[cell.strip() for cell in row] for row in csv.reader(handle)]
            rows = [row for row in rows if any(cell for cell in row)]
            if not rows:
                raise ValueError(f"CSV file {path.name} contains no rows")
            width = max(len(row) for row in rows)
            rows = [row + [""] * (width - len(row)) for row in rows]
            header, body = rows[0], rows[1:]
            markdown = tabulate(body, headers=header, tablefmt="github") if body else tabulate([header], tablefmt="github")
            grid = [[{"text": cell} for cell in row] for row in rows]
            report = {
                "metainfo": {
                    "document_id": document_id,
                    "source_filename": path.name,
                    "sha256": digest,
                    "pages_amount": 1,
                    "text_blocks_amount": 0,
                    "tables_amount": 1,
                    "pictures_amount": 0,
                    "equations_amount": 0,
                    "footnotes_amount": 0,
                },
                "content": [
                    {
                        "page": 1,
                        "content": [{"type": "table", "table_id": 0}],
                        "page_dimensions": {},
                    }
                ],
                "tables": [
                    {
                        "table_id": 0,
                        "page": 1,
                        "bbox": [0, 0, 0, 0],
                        "#-rows": len(rows),
                        "#-cols": width,
                        "markdown": markdown,
                        "html": "",
                        "json": {"data": {"grid": grid, "num_rows": len(rows), "num_cols": width}},
                    }
                ],
                "pictures": [],
            }
            tmp_path = output_dir / f".{document_id}.json.tmp"
            final_path = output_dir / f"{document_id}.json"
            with open(tmp_path, "w", encoding="utf-8") as out:
                json.dump(report, out, indent=2, ensure_ascii=False)
            tmp_path.replace(final_path)
            written.append(final_path)
        return written
