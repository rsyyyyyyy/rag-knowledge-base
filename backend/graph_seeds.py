"""Read-only local seed profiles. Only bibliographic data is suitable for lookup."""

import json
import re
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path, PureWindowsPath
from threading import Lock

from graph_entities import extract_entities
from metadata_enrichment import normalize_doi
from research_discovery import REFERENCE, _list, _paper, _reference_source
from search_text import normalized


_ABSTRACT = re.compile(r"(?im)^[ \t]*(?:a *r *t *i *c *l *e *i *n *f *o\s+)?"
                       r"(?:a *b *s *t *r *a *c *t|摘 *要)\b[：:—\s]*")
_AFTER_ABSTRACT = re.compile(r"(?im)^\s*(?:key\s*words|关键词|index terms|ccs concepts|"
                             r"acm reference format|(?:1[.、]?\s*)?(?:introduction|引言|绪论))")
_KEYWORDS = re.compile(r"(?im)^[ \t]*(?:key\s*words|关键词|关键字|index terms)\s*[:：—]?\s*([^\n]{3,220})$")
_NUMBERED = re.compile(r"(?m)^[ \t]*(?:[\[［【](\d{1,4})[\]］】]|(\d{1,3})[.)、][ \t]+)")
_YEAR = re.compile(r"(?:[.．]\s*|\()(1[89]\d{2}|20\d{2})[a-z]?\)?[.．](?![\da-z])\s*")
_PERIOD = re.compile(r"\.(?!\d)|[。．]")
_BOOK_TYPE = re.compile(r"[.．。]\s*([^.[\]。．]{6,150})\s*[\[［](?:[JCMDRPN]|EB)(?:/OL)?[\]］]", re.I)
_JOURNAL = re.compile(r"^(?:(?:[A-ZÀ-Þ][.-])+\s*[^,]{1,45},\s*)+(?:et al\.,\s*)?"
                      r"(.{14,240}?),\s*(?:in\s*:|(?:18|19|20)\d{2}\b|[A-Z][^,]{1,50}\((?:18|19|20)\d{2}\))",
                      re.S)
_DOI = re.compile(r"10\.\s*\d{4,9}/\s*[-._;()/:a-z0-9]+"
                  r"(?:(?<=[./-])\s*\n\s*(?=[-._;()/:a-z0-9]*\d)[-._;()/:a-z0-9]+){0,4}", re.I)
_ARXIV = re.compile(r"arxiv(?:\s*[:.]|\.org/(?:abs|pdf)/)\s*(\d{4})\.\s*(\d{4,5})(?!\d)", re.I)
_PRIVATE = re.compile(r"@|https?://|www\.|[/\\](?:users|home)[/\\]|[a-z]:[\\/]|\\\\|<[^>]+>", re.I)


def _clean(text):
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"(?<=\d\.)\s+(?=\d)", "", text)
    return " ".join(text.split()).strip(".,:;，。；： ")


def _doi(text):
    # The next page number and publisher's notes can be glued to a DOI.
    text = re.sub(r"(?<=\d{4})\.\s*\n\s*\d{3,5}$", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(?<=\d)(?:Con-?ference|Publisher:|ISSN|arXiv:|MainTrack).*$", "", text, flags=re.I)
    return normalize_doi(text)


def _keywords(title, metadata, opening):
    """Prefer author keywords and short title phrases. Never send tags or body sentences."""
    phrases = []
    for item in _list(metadata.get("keywords")):
        phrases.append(item)
    match = _KEYWORDS.search(opening)
    if match and re.search(r"[,;，；、]", match[1]) and not match[1].endswith("-") and all(
            len(part.split()) <= 6 for part in re.split(r"[,;，；、]", match[1])):
        phrases.extend(re.split(r"[,;，；、]", match[1]))
    # Title fragments tend to travel across fields better than a fixed task vocabulary.
    parts = re.split(r"(?i)\b(?:for|via|through|using|from|with|based on|towards?|in|of|and|on)\b"
                     r"|[;:：，,！？?]|(?:基于|面向|关于|中的|的|用于|与|及其)", title)
    phrases += sorted(parts, key=lambda s: -len(s.split()))
    seen = set()
    result = []
    for phrase in phrases:
        phrase = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", _clean(phrase))
        phrase = re.sub(r"(?i)^(?:the|an?)\s+", "", phrase)
        if (_PRIVATE.search(phrase) or len(phrase) > 64 or len(phrase.split()) > 6
                or phrase.endswith("-") or re.match(r"(?i)^(?:and|or|the|with|in)\s+", phrase)
                or not re.search(r"[^\W\d_]{2}", phrase) or re.search(r"[!?。！？]", phrase)):
            continue
        key = normalized(phrase)
        if key in seen or key in {"new", "approach", "method", "model", "paper", "study",
                                 "analysis", "模型", "方法", "研究", "分析", "未命名文献"}:
            continue
        seen.add(key)
        result.append(phrase)
    return result[:10]


def _reference_title(entry, number):
    chinese = _BOOK_TYPE.search(entry)
    if chinese:
        return chinese[1].strip()
    year = _YEAR.search(entry)
    if year:
        tail = entry[year.end():]
        stop = _PERIOD.search(tail)
        if stop:
            return tail[:stop.start()].strip()
    elif number is not None:
        journal = _JOURNAL.search(entry)
        if journal:
            return journal[1].strip()
        quoted = re.search(r'[“"]([^"”]{12,210})[”"]', entry)
        if quoted:
            return quoted[1]
    return ""


_CACHE, _LOCK = OrderedDict(), Lock()


def _family(entry):
    """Only infer a surname for unambiguous Latin initial formats."""
    text = _NUMBERED.sub("", entry, count=1).lstrip()
    match = re.match(r"([A-ZÀ-Þ][^\W\d_]{2,32}),\s*[A-Z]\.", text)
    if not match:
        match = re.match(r"(?:[A-Z]\.\s*){1,3}([A-ZÀ-Þ][^\W\d_]{2,32})[,.]", text)
    return match[1].casefold() if match else ""


def _references(db, paper, generation, directory=None):
    """Reuse immutable active-generation evidence when browsing or asking the graph."""
    database = db.execute("PRAGMA database_list").fetchone()[2]
    version = paper["version_id"]
    stamp = None
    if directory and re.fullmatch(r"[0-9a-f]{64}", version):
        try:
            stat = (Path(directory) / "uploads" / (version + ".pdf")).stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            pass
    key = (database, str(directory), generation, version, paper["id"], paper["filename"], paper["doi"], stamp)
    if database:
        with _LOCK:
            if key in _CACHE:
                _CACHE.move_to_end(key)
                return deepcopy(_CACHE[key])
    records = list(_reference_rows(db, paper, generation, directory))
    if database:
        with _LOCK:
            _CACHE[key] = deepcopy(records)
            while len(_CACHE) > 96:
                _CACHE.popitem(last=False)
    return records


def _reference_rows(db, paper, generation, directory):
    """Identifiable local entries. Never use a raw body fragment as a remote query."""
    from local_references import _parse, reference_pages
    from evidence_grounding import locate_quote

    version = paper["version_id"]
    pages = reference_pages(db, generation, version, directory)
    entries = _parse(pages, graph=True)
    if not entries:
        return
    chunks = {}
    for chunk, text, idx in db.execute("""
        SELECT id,content,json_extract(metadata,'$.page_index') FROM indexed_chunks
        WHERE generation=? AND json_valid(metadata)
        AND COALESCE(json_extract(metadata,'$.version_id'),?)=? ORDER BY rowid
    """, (generation, version, version)):
        page = idx + 1 if isinstance(idx, int) and idx >= 0 else None
        chunks.setdefault(page, []).append((chunk, text))

    rows, seen = {}, set()
    for entry in entries:
        title, doi, arxiv, page = (entry[k] for k in ("title", "doi", "arxiv", "page"))
        if (len(title) > 240 or len(title) < 16 and len(re.findall(r"[\u3400-\u9fff]", title)) < 6
                or not re.search(r"[^\W\d_]{3}", title)):
            title = ""
        key = doi or arxiv or (normalized(title), entry["year"])
        if not (title or doi or arxiv) or key in seen or doi and doi == paper["doi"]:
            continue
        quote = title or doi or "arXiv:" + arxiv
        # Prefer the verbatim title with its PDF coordinates. Split titles can
        # straddle index chunks or pages. In that case explicitly stay at page
        # precision instead of borrowing rectangles from the next entry.
        proof = None
        for chunk, text in chunks.get(page, ()):
            if not locate_quote(text, quote):
                continue
            if chunk not in rows:
                rows[chunk] = db.execute(
                    "SELECT id,content,metadata FROM indexed_chunks WHERE generation=? AND id=?",
                    (generation, chunk)).fetchone()
            try:
                proof = _reference_source(paper, version, rows[chunk], quote)
            except (KeyError, TypeError, ValueError):
                pass
            if proof:
                break
        if not proof and page is not None:
            proof = {"id": paper["id"], "document_version_id": version, "version_id": version,
                     "filename": paper["filename"], "page_index": page - 1, "rects": [],
                     "excerpt": entry["text"][:1200], "citation_precision": "page"}
        if proof:
            seen.add(key)
            yield {"title": title, "doi": doi, "arxiv": arxiv, "proof": proof,
                   "family": _family(entry["text"]),
                   "number": entry["number"], "year": entry["year"]}


def _reference_numbers(label, excerpt):
    text = normalized(excerpt)
    token = r"\s*".join(re.escape(c) for c in normalized(label) if not c.isspace())
    match = re.search(r"(?:(?<![a-z0-9-])|(?<=and))" + token + r"\s*\[([\d,\s]{1,25})\]", text)
    return [int(n) for n in re.findall(r"\d{1,4}", match[1])] if match else []


def _profile(db, paper, metadata, version, generation, directory):
    opening = "\n".join(row[0] for row in db.execute(
        "SELECT content FROM indexed_chunks WHERE generation=? AND json_valid(metadata) "
        "AND COALESCE(json_extract(metadata,'$.version_id'),?)=? ORDER BY rowid LIMIT 12",
        (generation, version, version)))
    opening = REFERENCE.split(opening, maxsplit=1)[0]
    abstract = metadata.get("abstract") or ""
    start = _ABSTRACT.search(opening)
    if not abstract and start:
        body = re.sub(r"(?i)^keywords:\s+(?=.{80})", "", opening[start.end():])
        abstract = _AFTER_ABSTRACT.split(body, maxsplit=1)[0]
    paper.update(version_id=version, abstract=_clean(abstract[:3500]),
                 keywords=_keywords(paper["title"], metadata, opening), facts=[])
    paper["references"] = _references(db, paper, generation, directory)


def load_seeds(catalog, document_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Return active seeds in request order and all local records for deduplication."""
    library, selected, versions = [], {}, {}
    wanted = set(document_ids)
    with catalog.connect() as db:
        db.execute("BEGIN")
        for doc_id, raw, version, generation in db.execute("""
                SELECT r.id,r.metadata,a.version_id,a.generation FROM catalog_records r
                LEFT JOIN active_indexes a ON a.doc_id=r.id WHERE r.kind='documents'"""):
            meta = json.loads(raw)["metadata"]
            meta["filename"] = PureWindowsPath(meta.get("filename") or "").name
            if _PRIVATE.search(meta.get("title") or ""):
                meta["title"] = ""
            paper = _paper(doc_id, meta)
            library.append(paper)
            if doc_id in wanted and generation:
                selected[doc_id] = paper.copy()
                versions[doc_id] = (version, generation)
                _profile(db, selected[doc_id], meta, version, generation, getattr(catalog, "directory", None))
        seeds = [selected[k] for k in dict.fromkeys(document_ids) if k in selected]
        if seeds:
            entities, links = extract_entities(db, seeds, versions)
            nodes = {node["id"]: node for node in entities}
            for edge in links:
                node = nodes[edge["target"]]
                role = edge.get("method_role") or edge["kind"]
                proof = edge.get("proof")
                if not proof or node["kind"] not in {"method", "dataset", "topic"} or role not in {
                        "uses", "studies", "proposed", "compares"}:
                    continue
                selected[edge["source"]]["facts"].append({
                    "kind": node["kind"], "role": role, "label": node["label"], "proof": proof,
                    "reference_numbers": _reference_numbers(node["label"], proof["excerpt"]),
                })
    return seeds, library
