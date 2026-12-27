"""Optional table corroboration using indexed word boxes on a cited PDF page.

Only accept unambiguous grouped headers with matching row, column and a score
also explicitly stated in the cited prose. Keep the original row as evidence.
"""
import re
from decimal import Decimal

from claim_checks import compact
from evidence_grounding import quote_span
from knowledge_search import KnowledgeScope


def _lines(hits):
    for source in hits:
        for line in source.get("source_map") or ():
            raw = source["excerpt"][line["start"]:line["end"]]
            if not line.get("words") or len(line.get("rect", [])) != 4:
                continue
            x, y, right, bottom = line["rect"]
            yield source, line, raw.strip(), (x+right)/2, (y+bottom)/2, bottom-y


def _cells(source, line):
    raw = source["excerpt"]
    for token in re.finditer(r"\S+", raw[line["start"]:line["end"]]):
        boxes = [w["rect"] for w in line["words"] if w.get("mapped") and w.get("rect")
                 and w["start"] < line["start"] + token.end() and w["end"] > line["start"] + token.start()]
        if boxes:
            yield token[0], (min(b[0] for b in boxes) + max(b[2] for b in boxes))/2


def _group(lines, name):
    for _, _, header, x, y, height in lines:
        if compact(header) != name or not height:
            continue
        for source, line, raw, _, top, _ in lines:
            if not .35 * height < top-y < 2.3 * height:
                continue
            labels = [(re.sub(r"[(（]?[↑↓%][)）]?", "", term), pos)
                      for term, pos in _cells(source, line)]
            if not 2 <= len(labels) <= 48 or any(not re.fullmatch(r"[A-Za-z\u3400-\u9fff][\w@.-]{0,24}", k)
                                               for k, _ in labels):
                continue
            # Repeated column sequences define a group. Never select by prefix or
            # assume a fixed left/right ordering of dataset versions.
            names = [s for s, _ in labels]
            width = len(set(names))
            if width < 2 or names != names[:width] * (len(names) // width):
                continue
            gap = min(b[1]-a[1] for a, b in zip(labels, labels[1:]))
            for start in range(0, len(names), width):
                group = labels[start:start+width]
                if abs(x-(group[0][1]+group[-1][1])/2) <= gap * .7:
                    yield top, height, group, gap, source, raw, header


def matched_rows(hits, name, excerpt):
    """Return only one matching data row. Abstain on repeated or incomplete rows."""
    lines, rows = list(_lines(hits)), []
    text = compact(excerpt)
    for top, h, group, gap, heading, raw, header in _group(lines, name):
        for src, line, label, _, y, _ in lines:
            if not .5*h < y-top < min(.35, 30*h):
                continue
            first = label.split()[0] if label else ""
            if len(first) < 2 or compact(first) not in text or not re.search("[a-zA-Z\u3400-\u9fff]", first):
                continue
            if any(top < q < y and ("↑" in s or "↓" in s or
                                    re.match(r"^(?:table|表)\s*\d", s, re.I))
                   for _, _, s, _, q, _ in lines):
                continue
            values, fragments = {}, [(heading, raw), (src, label)]
            for part, block, data, _, row, _ in lines:
                if abs(row-y) > h*.42:
                    continue
                for token, pos in _cells(part, block):
                    cols = [k for k, center in group if abs(pos-center) < gap*.46]
                    if len(cols) == 1 and re.fullmatch(r"[-+]?\d{1,12}(?:\.\d{1,12})?%?", token):
                        values.setdefault(cols[0], []).append(token)
                        fragments.append((part, data))
            if any(len(values.get(col, [])) != 1 for col, _ in group):
                continue
            data = {col: values[col][0] for col, _ in group}
            # A shared digit is insufficient. Require a matching named score.
            if not any(re.search(re.escape(col.casefold()) + r"(?:of|is|=|:|为|达到)" +
                                 re.escape(v.rstrip("%")) + r"(?!\d|\.\d)", text)
                       for col, v in data.items() if len(col) >= 2 and Decimal(v.rstrip("%")) != 0):
                continue
            unique = {(part["chunk_id"], snippet): part for part, snippet in fragments}
            proof = [quote_span(part, snippet) for (_, snippet), part in unique.items()]
            if proof and all(p and p["rects"] for p in proof):
                rows.append((header, first, data, proof))
    return rows[0] if len(rows) == 1 else None


def supplement(search, anchors, spans):
    if len(anchors) != 1 or len(spans) != 1:
        return None
    source = spans[0]
    page, key = source.get("page_index"), source["id"]
    if page is None or not source.get("source_map"):
        return None
    version = source["document_version_id"]
    session = search.session(KnowledgeScope(document_ids=[key]))
    try:
        page_rows = [k for k, _, _, p in session.passage_texts(key, version) if p == page]
        if len(page_rows) > 80:
            return None
        hits = [s for s in session.read_passages(page_rows) if s["id"] == key
                and s.get("document_version_id") == version and s.get("page_index") == page]
        return matched_rows(hits, next(iter(anchors)), source["excerpt"])
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        # A stale page or missing coordinates must never attach a different row.
        return None
