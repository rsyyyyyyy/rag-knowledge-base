"""Find prose explaining a selected figure, table or equation in the same indexed PDF."""
import json
import re
import unicodedata

from knowledge_search import KnowledgeScope


_GENERIC = set("the and for from with this that how what why explain figure fig table equation module "
               "modeling modelling model framework method architecture describe does into".split())
_METHOD = re.compile(r"方法|实现|机制|原理|模块|mechanism|module|implementation|method", re.I)
_IGNORED = re.compile(r"^(?:[\d.]+\s*)?(references|bibliography|参考文献|致谢|acknowledg)", re.I)


def _compact(text):
    # The layout parser sometimes joins every word, splits words across lines or emits math fonts.
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def _keywords(text):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9]{2,}|[\u3400-\u9fff]{2,}", text.casefold())
    keys = []
    for word in words:
        if word.isascii():
            if word not in _GENERIC:
                keys.append(word)
        else:
            keys.extend(word[i:i+2] for i in range(len(word)-1))
    return list(dict.fromkeys(keys))[:30]


def _reference(kind, label, question):
    """Compile a reference to this object, not Fig. 20 when Fig. 2 is selected."""
    name = {"figure": r"(?:fig(?:ure)?\.?|图)", "table": r"(?:table|表)",
            "formula": r"(?:eq(?:uation)?\.?|公式|式)"}.get(kind)
    if not name:
        return None
    value = unicodedata.normalize("NFKC", label + " " + question)
    if kind == "formula":
        # An argument like f(2) is not the equation number. Prefer the tag
        # at the end of the selected display, then an explicit user reference.
        tag = r"((?:[a-z]\.)?\d+(?:[.-]\d+)*[a-z]?)"
        match = re.search(r"(?:^|\s)\(\s*" + tag + r"\s*\)\s*$", unicodedata.normalize("NFKC", label), re.I)
        if not match:
            match = re.search(name + r"\s*\(?\s*" + tag, value, re.I)
    else:
        match = re.search(name + r"\s*\(?\s*([A-Z]?\d+(?:[.-]\d+)*|[IVXLCDM]+)(?!\d)", value, re.I)
    if not match:
        return None
    number = re.escape(match[1])
    pattern = name + r"\s*\(?\s*" + number + r"(?!\d|[.-]\d)"
    if kind == "formula":
        pattern += r"(?![a-z])|\(\s*" + number + r"\s*\)"
    return re.compile(pattern, re.I)


def _inside(rects, selection):
    left, top, right, bottom = selection
    count = sum(left <= (a+c)/2 <= right and top <= (b+d)/2 <= bottom for a, b, c, d in rects)
    return count > len(rects) * .7


def _rank(rows, request):
    label = request.region_label or ""
    ref = _reference(request.kind, label, request.question)
    terms = _keywords(request.question)
    caption = _keywords(label)
    method = _METHOD.search(request.question)
    ranked = []
    for chunk_id, text, head, page, boxes in rows:
        if not boxes or page is None or _IGNORED.search(head or ""):
            continue
        distance = abs(page - request.page_index)
        heading = _compact(head or "")
        # Conference headers can repeat the paper title (and query term) on every page.
        first, _, rest = text.partition("\n")
        if rest and re.search(r"(?:[A-Z]{2,10}['’]\d{2}|doi\.org/|conference|proceedings)", first, re.I):
            text = rest
        body = _compact(text)
        if len(body) < 20 or (not distance and _inside(json.loads(boxes), request.rect)):
            continue
        clean = unicodedata.normalize("NFKC", text)
        cited = bool(ref and ref.search(clean))
        heading_hits = sum(key in heading for key in terms)
        body_hits = sum(key in body for key in terms)
        label_hits = sum(key in body for key in caption)
        formula = request.kind == "formula" and not distance and re.search(
            r"where|denotes?|defined|represents?|其中|表示|定义|式中", clean, re.I)
        if not (heading_hits or body_hits or cited or formula or label_hits >= 2):
            continue
        proximity = 8 if not distance else 4 if distance == 1 else 0
        score = 17 * min(heading_hits, 2) + 5 * min(body_hits, 4) + min(label_hits, 4)
        score += proximity + 16 * cited + 14 * bool(formula)
        if method and heading_hits and re.search(r"method|mechanism|module|方法|机制|模块", heading):
            score += 8
        if method and re.search(r"[=∑∫]|where|denote|finally|subsequently|其中|最后", clean, re.I):
            score += 3
        if method and heading_hits and re.search(r"finally|subsequently|最终|随后", clean, re.I):
            score += 2
        if re.search(r"relatedwork|introduction|abstract|关键词|相关工作|引言|摘要", heading):
            score -= 10
        if not page and request.page_index > 0:
            score -= 6
        if score > 0:
            ranked.append((score, chunk_id, body))
    # Preserve reading order among equally relevant passages and suppress repeated headers.
    seen, ids = set(), []
    for _, chunk_id, text in sorted(ranked, key=lambda row: -row[0]):
        if text in seen:
            continue
        seen.add(text)
        ids.append(chunk_id)
        if len(ids) >= 12:
            break
    return ids


def related_sources(search, doc_id, request):
    """Use only the active generation of this exact version. Never run a vector/model call."""
    if not request.version_id:
        return []
    with search.catalog.connect() as db:
        # Stream lightweight fields without materializing every word map in a potentially long PDF.
        rows = db.execute("""
            SELECT c.id, c.content, json_extract(c.metadata, '$.section_heading'),
                   json_extract(c.metadata, '$.page_index'), json_extract(c.metadata, '$.rects_json')
            FROM indexed_chunks c JOIN active_indexes a ON a.generation = c.generation AND a.doc_id = c.doc_id
            WHERE c.doc_id = ? AND a.version_id = ? AND json_extract(c.metadata, '$.version_id') = ?
            ORDER BY c.rowid
        """, (doc_id, request.version_id, request.version_id))
        ids = _rank(rows, request)
    if not ids:
        return []
    session = search.session(KnowledgeScope(document_ids=[doc_id]))
    results = []
    # read_passages rechecks active generation under the index lock in case of concurrent reindexing.
    for source in session.read_passages(ids):
        if (source["id"] != doc_id or source.get("version_id") != request.version_id
                or source.get("document_version_id") != request.version_id or not source.get("rects")):
            continue
        public = {k: v for k, v in source.items() if k not in {"source_map", "elements", "evidence_id"}}
        results.append({**public, "citation_precision": "fragment"})
        if len(results) == 5:
            break
    return results
