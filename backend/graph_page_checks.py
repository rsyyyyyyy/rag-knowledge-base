"""Cross-check indexed graph excerpts against a version-pinned PDF text layer.

Multi-column layout can change reading order. A failed continuous match is a
reason to show a warning, not grounds to silently erase the underlying quote.
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

from pdf_evidence import pdf_version
from pdf_text import PDFIUM_LOCK, pdfium


def _fold(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


@lru_cache(maxsize=96)
def _pages(path, version, stamp, indices):
    if pdf_version(path) != version:
        return {}
    result = {}
    with PDFIUM_LOCK, pdfium.PdfDocument(path) as pdf:
        for index in indices:
            if index >= len(pdf):
                continue
            page = pdf[index]
            try:
                layer = page.get_textpage()
                try:
                    result[index] = _fold(layer.get_text_bounded()[:120000])
                finally:
                    layer.close()
            finally:
                page.close()
    return result


def check_graph_pages(directory, papers, links):
    if not directory:
        return
    versions = {paper["id"]: paper["version_id"] for paper in papers}
    grouped = defaultdict(list)
    for link in links:
        source = link.get("proof")
        if not source:
            continue
        version = versions.get(link["source"])
        page = source.get("page_index")
        source["page_check"] = "unavailable"
        if (version and re.fullmatch("[a-f0-9]{64}", version)
                and source.get("id") == link["source"] and source.get("document_version_id") == version
                and isinstance(page, int) and page >= 0 and source.get("excerpt")):
            grouped[version].append(source)
    for version, sources in grouped.items():
        path = Path(directory) / "uploads" / (version + ".pdf")
        indices = tuple(sorted({s["page_index"] for s in sources})[:24])
        try:
            stat = path.stat()
            pages = _pages(path, version, (stat.st_size, stat.st_mtime_ns), indices)
        except (OSError, ValueError, RuntimeError, pdfium.PdfiumError):
            continue
        for source in sources:
            page = pages.get(source["page_index"])
            phrase = _fold(source["excerpt"])
            if page and phrase:
                source["page_check"] = "continuous" if phrase in page else "review_layout"
