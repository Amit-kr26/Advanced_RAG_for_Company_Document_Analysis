"""Render one PDF page to PNG with the cited text highlighted."""

import io
import re
import threading

import pypdfium2 as pdfium
from PIL import Image, ImageDraw

SCALE = 2
MAX_PHRASES = 8
# PDFium is not thread-safe.
_LOCK = threading.Lock()


def search_phrases(quote):
    """Quotes taken from markdown tables never match the page verbatim, so fall back to their cells."""
    text = str(quote or "").strip()
    cells = [cell.strip() for cell in re.split(r"[|\n]", text)]
    cells = [cell for cell in cells if len(cell) >= 3 and not set(cell) <= set("-: ")]
    # Figures with separators or decimals ("96,995") are distinctive; bare years are not.
    figures = re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+", text)
    return [text], [*cells, *figures][:MAX_PHRASES]


def _find(textpage, phrase):
    match = textpage.search(phrase, match_case=False).get_next()
    if match is None:
        return []
    index, count = match
    return [textpage.get_rect(i) for i in range(textpage.count_rects(index, count))]


def render_page(path, page_number, quote=""):
    """Returns (png_bytes, highlighted). Raises IndexError for a page outside the document."""
    with _LOCK:
        document = pdfium.PdfDocument(str(path))
        try:
            if not 1 <= page_number <= len(document):
                raise IndexError(page_number)
            page = document[page_number - 1]
            textpage = page.get_textpage()
            whole, cells = search_phrases(quote)
            rects = [rect for phrase in whole if phrase for rect in _find(textpage, phrase)]
            if not rects:
                rects = [rect for phrase in cells for rect in _find(textpage, phrase)]
            image = page.render(scale=SCALE).to_pil().convert("RGBA")
            height = page.get_height()
        finally:
            document.close()
    if rects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for left, bottom, right, top in rects:
            box = (left * SCALE - 2, (height - top) * SCALE - 2, right * SCALE + 2, (height - bottom) * SCALE + 2)
            draw.rectangle(box, fill=(255, 196, 0, 90), outline=(214, 140, 0, 255))
        image = Image.alpha_composite(image, overlay)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), bool(rects)
