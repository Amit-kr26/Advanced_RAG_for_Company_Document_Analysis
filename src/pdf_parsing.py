import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from tabulate import tabulate

_log = logging.getLogger(__name__)

_CONVERTERS = {}


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_stem(value):
    stem = Path(str(value or "")).name
    stem = Path(stem).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned[:60] or "document"


def _process_chunk(pdf_paths, pdf_backend, output_dir):
    parser = PDFParser(pdf_backend=pdf_backend, output_dir=output_dir)
    success_count, _failure_count = parser.parse_and_export(pdf_paths)
    return success_count


class PDFParser:
    def __init__(
        self,
        pdf_backend=None,
        output_dir: Path = Path("./parsed_pdfs"),
    ):
        self.pdf_backend = pdf_backend
        self.output_dir = Path(output_dir)
        self.doc_converter = None

    def _create_document_converter(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            PdfPipelineOptions,
            TableFormerMode,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
        options.ocr_options = EasyOcrOptions(lang=["en"], force_full_page_ocr=False)
        options.table_structure_options.do_cell_matching = True
        options.table_structure_options.mode = TableFormerMode.ACCURATE
        format_option = PdfFormatOption(pipeline_options=options)
        if self.pdf_backend is not None:
            format_option.backend = self.pdf_backend
        cache_key = f"{os.getpid()}:{self.pdf_backend}"
        if cache_key not in _CONVERTERS:
            _CONVERTERS[cache_key] = DocumentConverter(format_options={InputFormat.PDF: format_option})
        return _CONVERTERS[cache_key]

    def convert_documents(self, input_doc_paths: list[Path]) -> Iterable:
        if self.doc_converter is None:
            self.doc_converter = self._create_document_converter()
        conv_results = self.doc_converter.convert_all(source=input_doc_paths)
        return conv_results
    
    def process_documents(self, conv_results: Iterable):
        from docling.datamodel.base_models import ConversionStatus
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        success_count = 0
        failure_count = 0
        accepted = {ConversionStatus.SUCCESS}
        partial = getattr(ConversionStatus, "PARTIAL_SUCCESS", None)
        if partial is not None:
            accepted.add(partial)
        for conv_res in conv_results:
            source_path = Path("document")
            try:
                raw_file = getattr(conv_res.input, "file", "")
                if isinstance(raw_file, (str, os.PathLike)):
                    source_path = Path(str(raw_file))
                else:
                    source_path = Path(str(getattr(raw_file, "name", "") or getattr(raw_file, "stem", "doc") or "doc"))
                if conv_res.status in accepted and conv_res.document is not None:
                    digest = _file_sha256(source_path) if source_path.exists() else hashlib.sha256(source_path.name.encode("utf-8")).hexdigest()
                    base_stem = re.sub(r"-[0-9a-f]{12}$", "", _safe_stem(source_path.stem), flags=re.IGNORECASE)
                    document_id = f"{base_stem}-{digest[:12]}"
                    processor = JsonReportProcessor()
                    data = conv_res.document.export_to_dict()
                    normalized_data = self._normalize_page_sequence(data)
                    processed_report = processor.assemble_report(
                        conv_res,
                        normalized_data,
                        document_id=document_id,
                        source_filename=source_path.name,
                        sha256=digest,
                    )
                    if self.output_dir is not None:
                        tmp_path = self.output_dir / f".{document_id}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
                        final_path = self.output_dir / f"{document_id}.json"
                        with tmp_path.open("w", encoding="utf-8") as fp:
                            json.dump(processed_report, fp, indent=2, ensure_ascii=False)
                        os.replace(tmp_path, final_path)
                    success_count += 1
                else:
                    failure_count += 1
                    _log.info("Document %s failed to convert with status %s", source_path.name, conv_res.status)
            except Exception as e:
                failure_count += 1
                _log.exception("Error processing document %s: %s", source_path.name, e)
        _log.info(f"Processed {success_count + failure_count} docs, of which {failure_count} failed")
        return success_count, failure_count

    def _normalize_page_sequence(self, data: dict) -> dict:
        if 'content' not in data or not data['content']:
            return data
        normalized_data = data.copy()
        existing_pages = {page.get('page') for page in data['content'] if isinstance(page, dict) and isinstance(page.get('page'), int)}
        if not existing_pages:
            normalized_data['content'] = []
            return normalized_data
        max_page = max(existing_pages)
        if max_page > 100000:
            _log.warning("Page number %s is implausibly large; leaving content unnormalized", max_page)
            return data
        by_page = {}
        for entry in data['content']:
            if isinstance(entry, dict) and isinstance(entry.get('page'), int) and entry['page'] not in by_page:
                by_page[entry['page']] = entry
        new_content = []
        for page_num in range(1, max_page + 1):
            new_content.append(by_page.get(page_num, {"page": page_num, "content": [], "page_dimensions": {}}))
        normalized_data['content'] = new_content
        return normalized_data

    def parse_and_export(self, input_doc_paths: list[Path] = None, doc_dir: Path = None):
        start_time = time.time()
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = sorted(p for p in Path(doc_dir).iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
        if not input_doc_paths:
            input_doc_paths = []
        total_docs = len(input_doc_paths)
        if total_docs == 0:
            raise ValueError("No documents to process")
        _log.info(f"Starting to process {total_docs} documents")
        conv_results = self.convert_documents(input_doc_paths)
        success_count, failure_count = self.process_documents(conv_results=conv_results)
        elapsed_time = time.time() - start_time
        if success_count + failure_count != total_docs:
            raise RuntimeError(f"Conversion returned {success_count + failure_count} of {total_docs} documents.")
        if failure_count > 0:
            error_message = f"Failed converting {failure_count} out of {total_docs} documents."
            _log.error(error_message)
            raise RuntimeError(error_message)
        _log.info(f"{'#'*50}\nCompleted in {elapsed_time:.2f} seconds. Successfully converted {success_count}/{total_docs} documents.\n{'#'*50}")
        return success_count, failure_count

    def parse_and_export_parallel(
        self,
        input_doc_paths: list[Path] = None,
        doc_dir: Path = None,
        optimal_workers: int = 10,
        chunk_size: int = None
    ):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        if input_doc_paths is None and doc_dir is not None:
            input_doc_paths = sorted(p for p in Path(doc_dir).iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
        if not input_doc_paths:
            input_doc_paths = []
        total_pdfs = len(input_doc_paths)
        if total_pdfs == 0:
            raise ValueError("No documents to process in parallel")
        if chunk_size is not None and int(chunk_size) < 1:
            raise ValueError("chunk_size must be >= 1")
        _log.info(f"Starting parallel processing of {total_pdfs} documents")
        cpu_count = multiprocessing.cpu_count()
        if optimal_workers is None:
            optimal_workers = min(cpu_count, total_pdfs)
        else:
            optimal_workers = max(1, min(int(optimal_workers), cpu_count, total_pdfs))
        if chunk_size is None:
            chunk_size = max(1, total_pdfs // optimal_workers)
        chunks = [
            input_doc_paths[i : i + chunk_size]
            for i in range(0, total_pdfs, chunk_size)
        ]
        start_time = time.time()
        processed_count = 0
        with ProcessPoolExecutor(max_workers=optimal_workers) as executor:
            futures = [
                executor.submit(
                    _process_chunk,
                    chunk,
                    self.pdf_backend,
                    self.output_dir,
                )
                for chunk in chunks
            ]
            for future in as_completed(futures):
                try:
                    processed_count += int(future.result())
                    _log.info("Processed chunk (%d/%d total)", processed_count, total_pdfs)
                except Exception as e:
                    _log.error(f"Error processing chunk: {str(e)}")
                    raise
        elapsed_time = time.time() - start_time
        _log.info(f"Parallel processing completed in {elapsed_time:.2f} seconds.")


class JsonReportProcessor:
    def assemble_report(self, conv_result, normalized_data=None, document_id=None, source_filename=None, sha256=None):
        data = normalized_data if normalized_data is not None else conv_result.document.export_to_dict()
        assembled_report = {}
        assembled_report['metainfo'] = self.assemble_metainfo(data, document_id=document_id, source_filename=source_filename, sha256=sha256)
        assembled_report['content'] = self.assemble_content(data)
        assembled_report['tables'] = self.assemble_tables(conv_result.document.tables, data, conv_result.document)
        assembled_report['pictures'] = self.assemble_pictures(data)
        return assembled_report
    
    def assemble_metainfo(self, data, document_id=None, source_filename=None, sha256=None):
        metainfo = {}
        origin = data.get('origin') or {}
        filename = source_filename or origin.get('filename', 'unknown.pdf')
        stem_value = Path(str(filename)).stem
        metainfo['source_stem'] = stem_value
        if document_id:
            metainfo['document_id'] = document_id
        if source_filename:
            metainfo['source_filename'] = source_filename
        if sha256:
            metainfo['sha256'] = sha256
        metainfo['pages_amount'] = len(data.get('content') or data.get('pages') or [])
        metainfo['text_blocks_amount'] = len(data.get('texts') or [])
        metainfo['tables_amount'] = len(data.get('tables') or [])
        metainfo['pictures_amount'] = len(data.get('pictures') or [])
        metainfo['equations_amount'] = len(data.get('equations') or [])
        metainfo['footnotes_amount'] = len([t for t in (data.get('texts') or []) if isinstance(t, dict) and t.get('label') == 'footnote'])
        return metainfo

    def expand_groups(self, body_children, groups, data=None, _depth=0, _seen=None):
        if groups is None:
            groups = []
        if _seen is None:
            _seen = set()
        expanded_children = []
        for item in body_children:
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']
                try:
                    ref_type, ref_num = ref.split('/')[-2:]
                    ref_num = int(ref_num)
                except (ValueError, AttributeError):
                    _log.warning("Skipping malformed ref: %s", ref)
                    expanded_children.append(item)
                    continue
                if ref_type == 'groups':
                    if ref_num < 0 or ref_num >= len(groups):
                        _log.warning("Skipping invalid group ref: %s", ref)
                        expanded_children.append(item)
                        continue
                    group = groups[ref_num]
                    if not isinstance(group, dict):
                        _log.warning("Skipping non-object group %s", ref)
                        continue
                    if ref_num in _seen or _depth > 10:
                        _log.warning("Skipping cyclic or overly nested group ref: %s", ref)
                        continue
                    group_id = ref_num
                    group_name = group.get('name', '') or ''
                    group_label = group.get('label', '') or ''
                    nested = self.expand_groups(group.get('children') or [], groups, data, _depth + 1, _seen | {ref_num})
                    for child in nested:
                        if not isinstance(child, dict):
                            continue
                        child_copy = child.copy()
                        child_copy.setdefault('group_id', group_id)
                        child_copy.setdefault('group_name', group_name)
                        child_copy.setdefault('group_label', group_label)
                        expanded_children.append(child_copy)
                else:
                    expanded_children.append(item)
                    # Headings (DOCX, HTML) and tables (captions) nest further content.
                    # Picture children are read by _process_picture_block.
                    nodes = (data or {}).get(ref_type) or []
                    if ref_type in ('texts', 'tables') and 0 <= ref_num < len(nodes) and _depth <= 10:
                        children = nodes[ref_num].get('children') or []
                        expanded_children.extend(self.expand_groups(children, groups, data, _depth + 1, _seen))
            else:
                expanded_children.append(item)
        return expanded_children
    
    @staticmethod
    def _first_prov(item):
        if not isinstance(item, dict):
            return {}
        prov = item.get('prov')
        if not isinstance(prov, list) or not prov:
            return {}
        first = prov[0]
        return first if isinstance(first, dict) else {}

    def _process_text_reference(self, ref_num, data):
        texts = data.get('texts') or []
        text_item = texts[ref_num] if 0 <= ref_num < len(texts) and isinstance(texts[ref_num], dict) else {}
        item_type = text_item.get('label') or 'text'
        content_item = {
            'text': text_item.get('text', ''),
            'type': item_type,
            'text_id': ref_num
        }
        orig_content = text_item.get('orig', '')
        if orig_content != text_item.get('text', ''):
            content_item['orig'] = orig_content
        if 'enumerated' in text_item:
            content_item['enumerated'] = text_item['enumerated']
        if 'marker' in text_item:
            content_item['marker'] = text_item['marker']
        return content_item
    
    def assemble_content(self, data):
        pages = {}
        for entry in data.get('content') or []:
            if isinstance(entry, dict) and isinstance(entry.get('page'), int) and entry['page'] not in pages:
                pages[entry['page']] = {
                    'page': entry['page'],
                    'content': [],
                    'page_dimensions': entry.get('page_dimensions') or {}
                }
        last_page = min(pages) if pages else 1

        def ensure_page(page_num):
            if page_num not in pages:
                pages[page_num] = {'page': page_num, 'content': [], 'page_dimensions': {}}
            return pages[page_num]

        body = data.get('body') or {}
        body_children = body.get('children') or []
        texts = data.get('texts') or []
        tables = data.get('tables') or []
        pictures = data.get('pictures') or []
        groups = data.get('groups', [])
        expanded_body_children = self.expand_groups(body_children, groups, data)
        for item in expanded_body_children:
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']
                try:
                    ref_type, ref_num = ref.split('/')[-2:]
                    ref_num = int(ref_num)
                except (ValueError, AttributeError):
                    _log.warning("Skipping malformed ref: %s", ref)
                    continue
                if ref_type == 'texts':
                    if ref_num < 0 or ref_num >= len(texts):
                        continue
                    text_item = texts[ref_num]
                    content_item = self._process_text_reference(ref_num, data)
                    if 'group_id' in item:
                        content_item['group_id'] = item['group_id']
                        content_item['group_name'] = item['group_name']
                        content_item['group_label'] = item['group_label']
                    prov = self._first_prov(text_item)
                    if isinstance(prov.get('page_no'), int):
                        page_num = prov['page_no']
                        target = ensure_page(page_num)
                    else:
                        _log.warning("Text item %s has no provenance; assigning to page %s", ref_num, last_page)
                        page_num = last_page
                        target = ensure_page(page_num)
                    last_page = page_num
                    target['content'].append(content_item)
                elif ref_type == 'tables':
                    if ref_num < 0 or ref_num >= len(tables):
                        continue
                    table_item = tables[ref_num]
                    content_item = {
                        'type': 'table',
                        'table_id': ref_num
                    }
                    prov = self._first_prov(table_item)
                    if isinstance(prov.get('page_no'), int):
                        page_num = prov['page_no']
                        target = ensure_page(page_num)
                    else:
                        _log.warning("Table item %s has no provenance; assigning to page %s", ref_num, last_page)
                        page_num = last_page
                        target = ensure_page(page_num)
                    last_page = page_num
                    target['content'].append(content_item)
                elif ref_type == 'pictures':
                    if ref_num < 0 or ref_num >= len(pictures):
                        continue
                    picture_item = pictures[ref_num]
                    content_item = {
                        'type': 'picture',
                        'picture_id': ref_num,
                        'children': self._process_picture_block(picture_item, data) if isinstance(picture_item, dict) else []
                    }
                    prov = self._first_prov(picture_item)
                    if isinstance(prov.get('page_no'), int):
                        page_num = prov['page_no']
                        target = ensure_page(page_num)
                    else:
                        _log.warning("Picture item %s has no provenance; assigning to page %s", ref_num, last_page)
                        page_num = last_page
                        target = ensure_page(page_num)
                    last_page = page_num
                    target['content'].append(content_item)
        sorted_pages = [pages[page_num] for page_num in sorted(pages.keys())]
        return sorted_pages

    def assemble_tables(self, tables, data, document=None):
        assembled_tables = []
        data_tables = [entry for entry in (data.get('tables') or []) if isinstance(entry, dict)]

        def ref_of(entry):
            if not isinstance(entry, dict):
                return None
            try:
                return int(str(entry.get('self_ref', '')).split('/')[-1])
            except (ValueError, AttributeError):
                return None

        objects = list(tables or [])
        objects_by_ref = {}
        dumped_by_index = []
        for table in objects:
            try:
                dumped = table.model_dump()
            except Exception:
                dumped = {}
            dumped_by_index.append(dumped)
            dumped_ref = ref_of(dumped)
            if dumped_ref is not None and dumped_ref not in objects_by_ref:
                objects_by_ref[dumped_ref] = (table, dumped)
        used_object_ids = set()
        for i, table_data in enumerate(data_tables):
            ref_num = ref_of(table_data)
            matched = None
            if ref_num is not None and ref_num in objects_by_ref:
                matched = objects_by_ref[ref_num]
                used_object_ids.add(id(matched[0]))
            elif ref_num is None and i < len(objects):
                candidate = objects[i]
                if id(candidate) not in used_object_ids:
                    matched = (candidate, dumped_by_index[i])
                    used_object_ids.add(id(candidate))
            if matched is not None:
                table_obj_source, table_json_obj = matched
                table_md = self._table_to_md(table_json_obj)
                try:
                    table_html = table_obj_source.export_to_html(doc=document)
                except Exception:
                    table_html = ""
            else:
                _log.warning("Table entry %d has no matching Docling object; synthesizing markdown from data grid", i)
                table_json_obj = {"data": table_data.get('data') or {}}
                table_md = self._table_to_md(table_json_obj)
                table_html = ""
            prov = self._first_prov(table_data)
            # Formats without pages (DOCX, HTML) put all text on page 1, so tables belong there too.
            table_page_num = prov.get('page_no') if isinstance(prov.get('page_no'), int) else 1
            bbox = prov.get('bbox') or {}
            if not isinstance(bbox, dict):
                bbox = {}
            table_bbox = [bbox.get('l', 0), bbox.get('t', 0), bbox.get('r', 0), bbox.get('b', 0)]
            grid_data = table_data.get('data') or {}
            if not isinstance(grid_data, dict):
                grid_data = {}
            if ref_num is None:
                ref_num = i
            assembled_tables.append(
                {
                    'table_id': ref_num,
                    'page': table_page_num,
                    'bbox': table_bbox,
                    '#-rows': grid_data.get('num_rows', 0),
                    '#-cols': grid_data.get('num_cols', 0),
                    'markdown': table_md,
                    'html': table_html,
                    'json': table_json_obj,
                }
            )
        for table in objects:
            if id(table) in used_object_ids:
                continue
            _log.warning("Docling table object has no matching data entry; skipping")
        return assembled_tables

    def _table_to_md(self, table):
        table_data = []
        grid = (table.get('data') or {}).get('grid') or []
        for row in grid:
            table_row = [cell.get('text', '') if isinstance(cell, dict) else '' for cell in row]
            table_data.append(table_row)
        if len(table_data) > 1 and len(table_data[0]) > 0:
            try:
                md_table = tabulate(
                    table_data[1:], headers=table_data[0], tablefmt="github"
                )
            except ValueError:
                md_table = tabulate(
                    table_data[1:],
                    headers=table_data[0],
                    tablefmt="github",
                    disable_numparse=True,
                )
        else:
            md_table = tabulate(table_data, tablefmt="github")
        return md_table

    def assemble_pictures(self, data):
        assembled_pictures = []
        for i, picture in enumerate(data.get('pictures') or []):
            children_list = self._process_picture_block(picture, data)
            try:
                ref_num = int(str(picture.get('self_ref', f'pictures/{i}')).split('/')[-1])
            except ValueError:
                ref_num = i
            prov = (picture.get('prov') or [None])[0] or {}
            picture_page_num = prov.get('page_no', 0)
            picture_bbox = prov.get('bbox') or {}
            picture_bbox = [
                picture_bbox.get('l', 0),
                picture_bbox.get('t', 0),
                picture_bbox.get('r', 0),
                picture_bbox.get('b', 0)
            ]
            picture_obj = {
                'picture_id': ref_num,
                'page': picture_page_num,
                'bbox': picture_bbox,
                'children': children_list,
            }
            assembled_pictures.append(picture_obj)
        return assembled_pictures
    
    def _process_picture_block(self, picture, data):
        children_list = []
        for item in picture.get('children') or []:
            if isinstance(item, dict) and '$ref' in item:
                ref = item['$ref']
                try:
                    ref_type, ref_num = ref.split('/')[-2:]
                    ref_num = int(ref_num)
                except (ValueError, AttributeError):
                    continue
                if ref_type == 'texts':
                    texts = data.get('texts') or []
                    if 0 <= ref_num < len(texts):
                        content_item = self._process_text_reference(ref_num, data)
                        children_list.append(content_item)
        return children_list
