import json
import logging
import os
import re
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class TextSplitter:
    def __init__(self, chunk_size=300, chunk_overlap=50, encoding_name="o200k_base"):
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=encoding_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def count_tokens(self, text):
        return len(self.encoding.encode(text))

    def _segments(self, lines):
        segments = []
        buffer = []
        buffer_is_table = False

        def flush():
            nonlocal buffer
            if buffer:
                segments.append((buffer_is_table, buffer))
                buffer = []

        for line in lines:
            is_table_line = line.lstrip().startswith("|")
            if buffer and is_table_line != buffer_is_table:
                flush()
            buffer_is_table = is_table_line
            buffer.append(line)
        flush()
        return segments

    def _verbalize_table(self, lines, heading_prefix, page):
        caption = f"Table on page {page}"
        if heading_prefix:
            caption += f" in section {heading_prefix}"
        sentences = [caption + "."]
        header = None
        for line in lines:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if not cells or all(set(cell) <= {"-", ":", " "} for cell in cells):
                continue
            if header is None:
                header = cells
                continue
            # Statements leave the row-label column unnamed; its cell still has to be searchable.
            pairs = [f"{name}: {value}" if name else value for name, value in zip(header, cells) if value]
            if pairs:
                sentences.append("; ".join(pairs) + ".")
        return " ".join(sentences)

    def _split_table(self, lines, page, heading_prefix, table_id):
        # Parsers pad cells to line columns up; the padding costs chunk and model tokens and carries nothing.
        lines = [re.sub(r"-{3,}", "---", re.sub(r" {2,}", " ", line)) for line in lines]
        header = []
        rows = lines
        if len(lines) >= 2 and lines[1].lstrip().startswith("|") and "---" in lines[1]:
            header = lines[:2]
            rows = lines[2:]
        max_tokens = self.chunk_size
        header_text = "\n".join(header)
        header_tokens = self.count_tokens(header_text) if header_text else 0
        chunks = []
        current = list(header)
        for row in rows:
            if self.count_tokens(row) > max_tokens:
                if current != header:
                    chunks.append("\n".join(current))
                    current = list(header)
                for piece in self.splitter.split_text(row):
                    if header_text and header_tokens + self.count_tokens(piece) <= max_tokens:
                        chunks.append(f"{header_text}\n{piece}")
                    else:
                        chunks.append(piece)
                continue
            candidate = current + [row]
            token_count = self.count_tokens("\n".join(candidate))
            if token_count > max_tokens and current != header:
                chunks.append("\n".join(current))
                current = list(header) + [row]
                if self.count_tokens("\n".join(current)) > max_tokens:
                    chunks.append(row)
                    current = list(header)
            elif token_count > max_tokens:
                chunks.append(row)
                current = list(header)
            else:
                current = candidate
        if current != header or not chunks:
            chunks.append("\n".join(current))
        result = []
        for text in chunks:
            if text.strip():
                result.append(
                    {
                        "page": page,
                        "length_tokens": self.count_tokens(text),
                        "text": text,
                        "type": "table",
                        "context_prefix": heading_prefix,
                        "table_id": table_id,
                        # Each piece is indexed by its own rows (the header is repeated in every piece).
                        "embed_text": self._verbalize_table(text.split("\n"), heading_prefix, page),
                    }
                )
        return result

    def _text_subsegments(self, lines):
        subsegments = []
        current = []
        prefix = ""
        for line in lines:
            stripped = line.strip()
            if re.match(r"^#{1,6}\s", stripped):
                if current:
                    subsegments.append((prefix, current))
                prefix = stripped.lstrip("#").strip()
                current = [line]
            else:
                current.append(line)
        if current:
            subsegments.append((prefix, current))
        return subsegments

    def _split_page(self, page, heading_prefix="", table_state=None):
        if table_state is None:
            table_state = {"count": 0}
        if not isinstance(page, dict):
            return [], heading_prefix
        text = page.get("text")
        if not isinstance(text, str) or not text.strip():
            return [], heading_prefix
        page_number = page.get("page")
        chunks = []
        for is_table, segment_lines in self._segments(text.splitlines()):
            segment_text = "\n".join(segment_lines).strip()
            if not segment_text:
                continue
            if is_table:
                table_state["count"] += 1
                table_id = f"table-{table_state['count']}"
                chunks.extend(self._split_table(segment_lines, page_number, heading_prefix, table_id))
                continue
            for prefix, sub_lines in self._text_subsegments(segment_lines):
                effective_prefix = prefix or heading_prefix
                sub_text = "\n".join(sub_lines).strip()
                if not sub_text:
                    continue
                for piece in self.splitter.split_text(sub_text):
                    if not piece.strip():
                        continue
                    chunks.append(
                        {
                            "page": page_number,
                            "length_tokens": self.count_tokens(piece),
                            "text": piece,
                            "type": "content",
                            "context_prefix": effective_prefix,
                            "table_id": None,
                        }
                    )
                if prefix:
                    heading_prefix = prefix
        return chunks, heading_prefix

    def _split_report(self, file_content, document_id):
        content = file_content.get("content")
        if not isinstance(content, dict):
            content = {}
            file_content["content"] = content
        pages = content.get("pages") or []
        chunks = []
        heading_prefix = ""
        table_state = {"count": 0}
        for page in pages:
            page_chunks, heading_prefix = self._split_page(page, heading_prefix, table_state)
            for chunk in page_chunks:
                chunk["id"] = f"{document_id}-c{len(chunks):06d}"
                if chunk.get("type") == "table" and chunk.get("table_id"):
                    chunk["table_id"] = f"{document_id}-{chunk['table_id']}"
                chunks.append(chunk)
        content["chunks"] = chunks
        return file_content

    def split_all_reports(self, input_dir, output_dir):
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        if not input_dir.exists():
            raise ValueError(f"Input directory does not exist: {input_dir}")
        report_paths = sorted(input_dir.glob("*.json"))
        if not report_paths:
            raise ValueError(f"No reports found in {input_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for report_path in report_paths:
            with open(report_path, encoding="utf-8") as handle:
                report_data = json.load(handle)
            document_id = Path(report_path).stem
            updated = self._split_report(report_data, document_id)
            chunk_count = len(updated["content"]["chunks"])
            if chunk_count == 0:
                logger.warning("Report %s produced no chunks; it will be skipped at ingestion", report_path.name)
            tmp_path = output_dir / f".{report_path.name}.tmp"
            final_path = output_dir / report_path.name
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(updated, handle, indent=2, ensure_ascii=False)
            os.replace(tmp_path, final_path)
            written.append(final_path)
            logger.info("Split %s into %d chunks", report_path.name, chunk_count)
        return written
