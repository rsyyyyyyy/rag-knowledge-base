"""Extract local bibliography entries with one-based PDF page evidence."""

import re
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from graph_seeds import _ARXIV, _DOI, _NUMBERED, _PRIVATE, _YEAR, _clean, _doi, _reference_title
from pdf_evidence import pdf_version
from pdf_text import PDFIUM_LOCK, clean_text, pdfium
from research_discovery import AFTER_REFERENCE, REFERENCE


_APPENDIX = re.compile(r"(?m)^[A-Z](?:\.\d+)?[ \t]+[A-Z](?:[^.,;:\n]|\.(?=\d)){3,75}$")
_AUTHOR_LINE = re.compile(r"\.\s*(?:18|19|20)\d{2}[a-z]?\.\s*$")
_NUMBERED_END = re.compile(r"(?im)^A[ \t]+Appendix\b")
_START_DATE = re.compile(r"^(?:18|19|20)\d{2}[a-z]?[.．]\s*|\[n\.\s*d\.\]\.\s*", re.I)
_DATE = re.compile(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)")
_LAST_YEAR = re.compile(r"(?m)(?<![\d.])(?:18|19|20)\d{2}[a-z]?\.[ \t]*$")
_SENTENCE = re.compile(r"(?<!\b[A-Z])(?<!\bDr)\.(?=\s|$)|[。．]|[!?](?=\s+In\b|$)")
_QUOTED = re.compile(r'(?:^|[,，]\s*)[“"]([^"”]{3,350})[”"]')


def _section(pages):
    """Keep only the bibliography, including continuations across pages."""
    result = []
    started = numbered = False
    for page, text in pages:
        heading = REFERENCE.search(text)
        if heading:
            started = True
            text = text[heading.end():]
        if not started:
            continue
        text = text.strip()
        if not result:
            numbered = bool(_NUMBERED.match(text))
        # "A Large-Scale Dataset..." may be part of a numbered title.
        extra = _NUMBERED_END.search(text) if numbered else next(
            (m for m in _APPENDIX.finditer(text)
             if not _AUTHOR_LINE.search(text[max(0, m.start() - 16):m.start()])), None)
        end = min(filter(None, [AFTER_REFERENCE.search(text), extra]),
                  key=lambda m: m.start(), default=None)
        if end:
            text = text[:end.start()].strip()
        if text:
            result.append((page, text))
        if end:
            break
    return result


def _pdf_pages(directory, version, pages):
    """PDFium preserves word spaces that some older chunk parsers dropped."""
    if not directory or not pages or not re.fullmatch(r"[0-9a-f]{64}", version):
        return []
    if any(page is None for page, _ in pages):
        return []
    folder = (Path(directory) / "uploads").resolve()
    path = (folder / (version + ".pdf")).resolve()
    try:
        if path.parent != folder or not path.is_file() or pdf_version(path) != version:
            return []
        result = []
        with PDFIUM_LOCK, pdfium.PdfDocument(path) as pdf:
            for number, _ in pages:
                page = pdf[number - 1]
                try:
                    layer = page.get_textpage()
                    try:
                        text = clean_text(layer.get_text_bounded()).replace("\r", "")
                    finally:
                        layer.close()
                finally:
                    page.close()
                if not text:
                    return []
                # PDFium encodes discretionary hyphens as a control character.
                text = re.sub(r"\x02(?=(?:a|an|the) )", " ", text)
                text = text.replace("\x02", "").replace("\xad", "")
                text = re.sub(r"(?m)[ \t]+´$", "", text)
                text = re.sub(r"(?m)^Published as a conference paper at .+\n|\n\d{1,6}$", "", text)
                result.append((number, text))
        return _section(result)
    except (OSError, ValueError, IndexError, pdfium.PdfiumError):
        return []


def _entries(text):
    """Find boundaries before parsing titles so DOIs stay with their authors."""
    markers = list(_NUMBERED.finditer(text))
    if markers and (markers[0][1] or markers[0].start() == 0):
        if markers[0].start() and text[:markers[0].start()].strip():
            yield from _entries(text[:markers[0].start()].strip())
        for i, match in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            yield match.start(), text[match.start():end].strip(), match.end() - match.start()
        return

    # Mask identifiers without changing offsets. A DOI may contain ".2023.".
    masked = _DOI.sub(lambda m: " " * len(m[0]), text)
    years = list(_YEAR.finditer(masked))
    if not years:
        # Some conference styles put the year at the end of every entry.
        start = 0
        for year in _LAST_YEAR.finditer(masked):
            yield start, text[start:year.end()].strip(), 0
            start = year.end() + 1
        if text[start:].strip():
            yield start, text[start:].strip(), 0
        return

    # Walk back over wrapped author lists. A preceding complete sentence
    # generally ends the previous publisher, page range, URL or DOI.
    start = 0
    for prev, year in zip(years, years[1:]):
        line = text.rfind("\n", prev.end(), year.start()) + 1
        if not line:
            continue
        while line > prev.end():
            above = text.rfind("\n", prev.end(), line - 1) + 1
            before = text[above:line].strip()
            if not above or (before.endswith(".") and not re.search(r"\b[A-Z]\.$", before)):
                break
            if "://" in before or _DOI.search(before):
                break
            line = above
        yield start, text[start:line].strip(), 0
        start = line
    yield start, text[start:].strip(), 0


def _title(entry, numbered):
    year = _YEAR.search(entry) or _START_DATE.search(entry)
    quoted = _QUOTED.search(entry)
    if quoted:
        title = quoted[1]
    elif year and year.end() < len(entry):
        tail = entry[year.end():].strip()
        stop = _SENTENCE.search(tail)
        title = tail[:stop.start()] if stop else (_reference_title(entry, None) or tail)
    else:
        # A final "(2020)." belongs to the venue, not an author-year prefix.
        title = _reference_title(entry.rstrip(". \n"), 1 if numbered else None)
        if numbered and title:
            # The journal parser may leave names after non-ASCII initials.
            title = re.sub(r"^(?:(?:[^\W\d_]\.)+\s*[^,]{1,40},\s*)+", "", title)
        if not title and _DATE.search(entry):
            # Author. Title. Venue, Year.
            split = _SENTENCE.split(entry, maxsplit=2)
            if len(split) == 3 and _DATE.search(split[2]):
                title = split[1]
        elif not title and numbered:
            # Numbered works with an explicit author statement but no year.
            split = _SENTENCE.split(entry.rstrip(". "), maxsplit=2)
            if len(split) == 2 and len(split[0]) <= 90:
                title = split[1]
    title = _clean(title)
    if (len(title) > 350 or _PRIVATE.search(title) or re.match(r"(?i)^(?:doi\b|arxiv\b|10\.\d+/)", title)
            or not re.search(r"[^\W\d_]{2}", title)):
        return ""
    return title


def _parse(pages, *, graph=False):
    if not pages:
        return []
    starts, parts, size = [], [], 0
    for page, content in pages:
        starts.append(size)
        parts.append(content)
        size += len(content) + 1
    result = []
    for offset, text, prefix in _entries("\n".join(parts)):
        entry = text[prefix:].strip()
        if not entry:
            continue
        identifiers = {_doi(m[0]) for m in _DOI.finditer(entry)} - {""}
        body = _DOI.sub("", entry)
        date = _YEAR.search(body) or _START_DATE.search(body) or _LAST_YEAR.search(body) or _DATE.search(body)
        year = _DATE.search(date[0]) if date else None
        row = {
            "title": _title(body, bool(prefix)),
            "doi": next(iter(identifiers)) if len(identifiers) == 1 else "",
            "year": int(year[0]) if year else None,
            "page": pages[bisect_right(starts, offset) - 1][0],
            "text": text,
        }
        if graph:
            number = _NUMBERED.match(text)
            arxiv = {m[1] + "." + m[2] for m in _ARXIV.finditer(body)}
            row.update(number=int(number[1] or number[2]) if number else None,
                       arxiv=arxiv.pop() if len(arxiv) == 1 and not identifiers else "")
            # A malformed entry may have swallowed a second reference.
            # Never bind a title or identifier across an ambiguous boundary.
            if len(identifiers) > 1:
                continue
        result.append(row)
    return result


@lru_cache(maxsize=96)
def _pdf_bibliography(directory, version, stamp, numbers):
    # Bound cache by document version and file identity, never by a mutable paper ID.
    return tuple(_pdf_pages(directory, version, [(p, "") for p in numbers]))


def _original(directory, version, pages):
    if not directory or not re.fullmatch(r"[0-9a-f]{64}", version) or not pages:
        return ()
    try:
        stat = (Path(directory) / "uploads" / (version + ".pdf")).stat()
    except OSError:
        return ()
    return _pdf_bibliography(str(directory), version, (stat.st_mtime_ns, stat.st_size),
                             tuple(page for page, _ in pages))


def reference_pages(db, generation, version, directory):
    """Use the same snapshot for the graph, recommendation and reference list."""
    chunks = {}
    for index, content in db.execute("""
        SELECT json_extract(metadata,'$.page_index'), content FROM indexed_chunks
        WHERE generation=? AND json_valid(metadata)
        AND COALESCE(json_extract(metadata,'$.version_id'),?)=? ORDER BY rowid
    """, (generation, version, version)):
        page = index + 1 if isinstance(index, int) and index >= 0 else None
        chunks.setdefault(page, []).append(content)
    pages = _section((p, "\n".join(parts)) for p, parts in chunks.items())
    return _original(directory, version, pages) or pages


def local_references(catalog, document_id: str) -> list[dict]:
    """Read the active version only. Missing documents or bibliographies give []."""
    with catalog.connect() as db:
        row = db.execute("""
            SELECT a.version_id, a.generation FROM active_indexes a
            JOIN catalog_records r ON r.id=a.doc_id AND r.kind='documents'
            WHERE a.doc_id=?
        """, (document_id,)).fetchone()
        if not row:
            return []
        return _parse(reference_pages(db, row[1], row[0], getattr(catalog, "directory", None)))
