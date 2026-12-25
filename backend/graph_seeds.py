"""Read-only local seed profiles. Only bibliographic data is suitable for lookup."""

import json
import re
from pathlib import PureWindowsPath

from graph_entities import extract_entities
from metadata_enrichment import normalize_doi
from research_discovery import AFTER_REFERENCE, REFERENCE, _list, _paper, _reference_source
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


def _reference_parts(text):
    """Parse only bounded bibliography entries; never substitute arbitrary chunk text."""
    markers = list(_NUMBERED.finditer(text))
    if markers and (markers[0][1] or not text[:markers[0].start()].strip()):
        for i, marker in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            yield int(marker[1] or marker[2]), text[marker.end():end].strip()
        return
    # Author-year styles can have several entries in one chunk. Do not bind
    # a DOI to a different author's title when the entry boundary is unclear.
    years = list(_YEAR.finditer(text))
    if len(years) <= 1:
        yield None, text
        return
    for i, year in enumerate(years):
        end = years[i+1].start() if i+1 < len(years) else len(text)
        yield None, text[year.start():end]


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


def _references(db, paper, generation):
    seen = set()
    in_refs = False
    for chunk, content in db.execute(
            "SELECT id,content FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 640", (generation,)):
        heading = REFERENCE.search(content)
        if heading:
            in_refs = True
            content = content[heading.end():]
        if not in_refs:
            continue
        end = AFTER_REFERENCE.search(content) or re.search(
            r"(?m)^\s*[A-Z](?:\.\d+)?\s+[A-Z][^.,;:\n]{3,58}$", content)
        if end:
            content = content[:end.start()]
        row = None
        for number, entry in _reference_parts(content):
            raw_title = _reference_title(entry, number)
            title = _clean(raw_title)
            if (len(title) > 240 or _PRIVATE.search(title)
                    or (len(title) < 16 and len(re.findall(r"[\u3400-\u9fff]", title)) < 6)
                    or not re.search(r"[^\W\d_]{3}", title)):
                title = ""
            found = list(_DOI.finditer(entry))
            arxiv_ids = list(_ARXIV.finditer(entry))
            arxiv = f"{arxiv_ids[0][1]}.{arxiv_ids[0][2]}" if len(arxiv_ids) == 1 else ""
            if len(found) == 1 and title and entry.find(raw_title) < found[0].start():
                pairs = [(title, raw_title, _doi(found[0][0]))]
            else:
                pairs = [(title, raw_title, "")] if title else []
                pairs += [("", m[0], _doi(m[0])) for m in found]
            if not pairs and arxiv:
                pairs.append(("", arxiv_ids[0][0], ""))
            if len(pairs) > 1:
                arxiv = ""
            for name, quote, doi in pairs:
                key = doi or arxiv or normalized(name)
                if not key or key in seen or doi and doi == paper["doi"]:
                    continue
                if not row:
                    row = db.execute("SELECT id,content,metadata FROM indexed_chunks WHERE generation=? AND id=?",
                                     (generation, chunk)).fetchone()
                try:
                    proof = _reference_source(paper, paper["version_id"], row, quote)
                except (KeyError, ValueError, TypeError):
                    continue
                if proof:
                    seen.add(key)
                    date = re.search(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)", _DOI.sub("", entry))
                    yield {"doi": doi, "arxiv": arxiv, "title": name, "number": number, "proof": proof,
                           "year": int(date[0]) if date else None}
                    if len(seen) == 120:
                        return
        if end:
            break


def _reference_numbers(label, excerpt):
    text = normalized(excerpt)
    token = r"\s*".join(re.escape(c) for c in normalized(label) if not c.isspace())
    match = re.search(r"(?:(?<![a-z0-9-])|(?<=and))" + token + r"\s*\[([\d,\s]{1,25})\]", text)
    return [int(n) for n in re.findall(r"\d{1,4}", match[1])] if match else []


def _profile(db, paper, metadata, version, generation):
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
    paper["references"] = list(_references(db, paper, generation))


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
                _profile(db, selected[doc_id], meta, version, generation)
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
