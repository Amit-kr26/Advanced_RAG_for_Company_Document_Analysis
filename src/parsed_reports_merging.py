import logging
import re
from typing import List
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class PageTextPreparation:

    def process_reports(
        self, 
        reports_dir: Path = None, 
        reports_paths: List[Path] = None, 
        output_dir: Path = None
    ):
        all_reports = []
        errors = []
        if reports_dir and output_dir and Path(reports_dir).resolve() == Path(output_dir).resolve():
            raise ValueError("output_dir must differ from reports_dir")
        if reports_dir:
            reports_paths = list(Path(reports_dir).glob('*.json'))
        if not reports_paths:
            raise ValueError("No reports provided: pass reports_dir or non-empty reports_paths")
        for report_path in reports_paths:
            try:
                with open(report_path, 'r', encoding='utf-8') as file:
                    report_data = json.load(file)
                if not isinstance(report_data, dict):
                    raise ValueError("Report is not a JSON object")
                full_report_text = self.process_report(report_data)
            except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError, AttributeError) as e:
                logger.error("Failed report %s: %s", report_path, e)
                errors.append(f"{Path(report_path).name}: {e}")
                continue
            report = {"metainfo": report_data.get('metainfo', {}), "content": full_report_text}
            all_reports.append(report)
            if output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = output_dir / f".{Path(report_path).name}.tmp"
                final_path = output_dir / Path(report_path).name
                with open(tmp_path, 'w', encoding='utf-8') as file:
                    json.dump(report, file, indent=2, ensure_ascii=False)
                tmp_path.replace(final_path)
        if errors:
            raise RuntimeError(f"Failed to merge {len(errors)} report(s): " + "; ".join(errors[:10]))
        return all_reports
        
    def process_report(self, report_data):
        tables_by_id = {}
        for table in report_data.get("tables") or []:
            if isinstance(table, dict) and table.get("table_id") is not None and table["table_id"] not in tables_by_id:
                tables_by_id[table["table_id"]] = table
        processed_pages = []
        total_corrections = 0
        for page_content in (report_data.get("content") or []):
            if not isinstance(page_content, dict):
                logger.warning("Skipping non-object page entry in report")
                continue
            page_number = page_content.get("page")
            if page_number is None:
                logger.warning("Skipping page entry without a page number")
                continue
            page_text = self.prepare_page_text(page_content, tables_by_id)
            cleaned_text, corrections_count, corrections = self._clean_text(page_text)
            total_corrections += corrections_count
            page_data = {
                "page": page_number,
                "text": cleaned_text
            }
            processed_pages.append(page_data)
        if total_corrections > 0:
            sha = (report_data.get('metainfo') or {}).get('source_stem', 'unknown')
            logger.info("Fixed %d occurrences in %s", total_corrections, sha)
        processed_report = {
            "chunks": [],
            "pages": processed_pages
        }
        return processed_report

    def prepare_page_text(self, page_data, tables_by_id):
        if not page_data or "content" not in page_data:
            return ""
        blocks = page_data["content"] or []
        filtered_blocks = self._filter_blocks([b for b in blocks if isinstance(b, dict)])
        final_blocks = self._apply_formatting_rules(filtered_blocks, tables_by_id)
        if final_blocks:
            final_blocks[0] = final_blocks[0].lstrip()
            final_blocks[-1] = final_blocks[-1].rstrip()
        return "\n".join(final_blocks)

    def _filter_blocks(self, blocks):
        filtered_blocks = []
        for block in blocks:
            block_type = block.get("type")
            if block_type == "page_footer":
                continue
            if block_type == "picture":
                children = block.get("children") or []
                child_texts = [str(child.get("text") or "").strip() for child in children if isinstance(child, dict) and str(child.get("text") or "").strip()]
                if child_texts:
                    filtered_blocks.append(block)
                continue
            filtered_blocks.append(block)
        return filtered_blocks
    
    def _clean_text(self, text):
        command_mapping = {
            'zero': '0',
            'one': '1', 
            'two': '2',
            'three': '3',
            'four': '4',
            'five': '5',
            'six': '6',
            'seven': '7',
            'eight': '8',
            'nine': '9',
            'period': '.',
            'comma': ',',
            'colon': ":",
            'hyphen': "-",
            'percent': '%',
            'dollar': '$',
            'space': ' ',
            'plus': '+',
            'minus': '-',
            'slash': '/',
            'asterisk': '*',
            'lparen': '(',
            'rparen': ')',
            'parenright': ')',
            'parenleft': '(',
            'wedge.1_E': '',
        }
        if not isinstance(text, str):
            return "", 0, []
        recognized_commands = "|".join(re.escape(key) for key in command_mapping.keys())
        slash_command_pattern = rf"/({recognized_commands})(\.pl\.tnum|\.tnum\.pl|\.pl|\.tnum|\.case|\.sups)(?![A-Za-z])"
        corrections = []
        def replace_command(match):
            base_command = match.group(1)
            replacement = command_mapping.get(base_command)
            if replacement is not None:
                corrections.append((match.group(0), replacement))
            return replacement if replacement is not None else match.group(0)
        def replace_glyph(match):
            corrections.append((match.group(0), ''))
            return ''
        def replace_cap(match):
            original = match.group(0)
            replacement = match.group(1)
            corrections.append((original, replacement))
            return replacement
        text = re.sub(slash_command_pattern, replace_command, text)
        text = re.sub(r'glyph<[^>]*>', replace_glyph, text)
        text = re.sub(r'/([A-Z])\.cap', replace_cap, text)
        return text, len(corrections), corrections
    
    def _block_ends_with_colon(self, block):
        block_type = block.get("type")
        text = (block.get("text") or "").rstrip()
        if block_type in {"text", "caption", "section_header", "paragraph"}:
            return text.endswith(":")
        return False

    def _apply_formatting_rules(self, blocks, tables_by_id):
        page_header_in_first_3 = False
        section_header_in_first_3 = False
        for blk in blocks[:3]:
            blk_type = blk.get("type") if isinstance(blk, dict) else None
            if blk_type == "page_header":
                page_header_in_first_3 = True
            if blk_type == "section_header":
                section_header_in_first_3 = True
        final_blocks = []
        first_section_header_index = 0
        i = 0
        n = len(blocks)
        while i < n:
            block = blocks[i]
            block_type = block.get("type")
            text = (block.get("text") or "").strip()
            if block_type == "page_header":
                prefix = "\n# " if i < 3 else "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue
            if block_type == "section_header":
                first_section_header_index += 1
                if (
                    first_section_header_index == 1
                    and i < 3
                    and not page_header_in_first_3
                ):
                    prefix = "\n# "
                else:
                    prefix = "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue
            if block_type == "paragraph":
                next_is_group = (
                    self._block_ends_with_colon(block)
                    and i + 1 < n
                    and blocks[i + 1].get("type") in ("table", "list_item")
                )
                if not next_is_group:
                    if text:
                        final_blocks.append(f"{text}\n")
                    i += 1
                    continue
            if block_type == "table" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "table"
            ):
                group_blocks = []
                header_for_table = None
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_table = block
                    table_block = blocks[i + 1]
                    i += 2
                else:
                    table_block = block
                    i += 1
                if header_for_table:
                    group_blocks.append(header_for_table)
                group_blocks.append(table_block)
                if i < n:
                    maybe_text_block = blocks[i]
                    if maybe_text_block.get("type") == "text":
                        if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                            group_blocks.append(maybe_text_block)
                            i += 1
                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1
                group_text = self._render_table_group(group_blocks, tables_by_id)
                final_blocks.append(group_text)
                continue
            if block_type == "list_item" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "list_item"
            ):
                group_blocks = []
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_list = block
                    i += 1
                    group_blocks.append(header_for_list)
                while i < n and blocks[i].get("type") == "list_item":
                    group_blocks.append(blocks[i])
                    i += 1
                if i < n and blocks[i].get("type") == "text":
                    if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                        group_blocks.append(blocks[i])
                        i += 1
                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1
                group_text = self._render_list_group(group_blocks)
                final_blocks.append(group_text)
                continue
            if block_type == "picture":
                for child in block.get("children") or []:
                    if isinstance(child, dict):
                        child_text = (child.get("text") or "").strip()
                        if child_text:
                            final_blocks.append(f"{child_text}\n")
                i += 1
                continue
            if block_type in (
                "text",
                "caption",
                "footnote",
                "checkbox_selected",
                "checkbox_unselected",
                "formula",
            ):
                if not text.strip():
                    i += 1
                    continue
                else:
                    final_blocks.append(f"{text}\n")
                    i += 1
                continue
            logger.warning("Unknown block type %r, passing through as text", block_type)
            if text:
                final_blocks.append(f"{text}\n")
            i += 1
        return final_blocks

    def _render_table_group(self, group_blocks, tables_by_id):
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = (blk.get("text") or "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")
            elif blk_type == "table":
                table_id = blk.get("table_id")
                if table_id is None:
                    logger.warning("Table block without table_id skipped")
                    continue
                table_markdown = self._get_table_by_id(tables_by_id, table_id)
                chunk.append(f"{table_markdown}\n")
            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")
            else:
                logger.warning("Unexpected block type %r in table group, passing through", blk_type)
                if blk_text:
                    chunk.append(f"{blk_text}\n")
        return "\n" + "".join(chunk) + "\n"

    def _render_list_group(self, group_blocks):
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = (blk.get("text") or "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")
            elif blk_type == "list_item":
                chunk.append(f"- {blk_text}\n")
            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")
            elif blk_type == "checkbox_selected":
                chunk.append(f"[x] {blk_text}\n")
            elif blk_type == "checkbox_unselected":
                chunk.append(f"[ ] {blk_text}\n")
            else:
                chunk.append(f"{blk_text}\n")
        return "\n" + "".join(chunk) + "\n"

    def _get_table_by_id(self, tables_by_id, table_id):
        table = tables_by_id.get(table_id)
        if table is None:
            logger.warning("Table ID=%s not found, returning empty string", table_id)
            return ""
        return table.get("markdown", "") or ""
