"""Turn request-local T3 citations into version-pinned chat sources."""
import json
import re
import sqlite3

from scoped_reading import ReadingUnavailable, _text_source, _visual_source


_STALE = "引用的文献或原文位置已变化，请重新提问。"


def _text(db, span, base):
    chunk, section = span["chunk_id"], span["section_id"]
    row = db.execute("""
        SELECT c.content,c.metadata,r.page_index FROM indexed_chunks c
        JOIN active_indexes a ON a.doc_id=c.doc_id AND a.generation=c.generation
        JOIN source_ranges r ON r.chunk_id=c.id AND r.generation=c.generation
        WHERE c.doc_id=? AND c.generation=? AND a.version_id=? AND c.id=? AND r.section_id=?
        """, (base["id"], base["index_generation"], base["version_id"], chunk, section)).fetchone()
    if not row:
        raise ReadingUnavailable(_STALE)
    text, raw, page = row
    meta = json.loads(raw)
    lo, hi = span["excerpt_start"], span["excerpt_end"]
    if (not 0 <= lo < hi <= len(text) or span["excerpt"] != text[lo:hi]
            or span.get("page_index", page) != page
            or span.get("version_id") not in (None, base["version_id"])
            or meta.get("version_id") not in (None, base["version_id"])
            or span.get("text_sha256") != meta.get("text_sha256")):
        raise ReadingUnavailable(_STALE)
    # Recompute page-local boxes from the original offsets, never by matching
    # generated prose. The T2 projector also joins adjacent words on one line.
    source = dict(base, chunk_id=chunk, section_id=section, excerpt=text,
                  text_sha256=meta.get("text_sha256"),
                  elements=json.loads(meta.get("elements_json") or "[]"),
                  source_map=json.loads(meta.get("source_map_json") or "[]"),
                  rects=json.loads(meta.get("rects_json") or "[]"))
    if page is not None:
        source["page_index"] = page
    piece = _text_source(source, lo, hi)
    if not piece:
        raise ReadingUnavailable(_STALE)
    return piece, (chunk, piece["excerpt_start"], piece["excerpt_end"])


def _visual(db, span, base):
    row = db.execute("""
        SELECT v.id,v.page_index,v.kind,v.number,v.rect,v.format,v.content,v.label
        FROM visual_objects v JOIN visual_manifests m ON m.generation=v.generation
        JOIN active_indexes a ON a.doc_id=m.doc_id AND a.generation=m.generation
                             AND a.version_id=m.version_id
        WHERE m.doc_id=? AND m.generation=? AND m.version_id=? AND v.id=?
        """, (base["id"], base["index_generation"], base["version_id"], span["object_id"])).fetchone()
    if not row or tuple(row[1:4]) != (span["page_index"], span["kind"], span["number"]):
        raise ReadingUnavailable(_STALE)
    source = _visual_source(base, row)
    left, top, right, bottom = source["rects"][0]
    if source["rects"] != span["rects"] or not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ReadingUnavailable(_STALE)
    return source, (source["object_id"],)


def grounded_sources(db, result, filenames, start=1):
    """Return chat sources and the one-to-many local alias → global ID mapping.

    Only the validated citations of the last accepted state are publishable.
    Each page keeps its own link. Never infer adjacency from alias order.
    """
    sources, numbers, seen = [], {}, {}
    try:
        for alias, spans in result["citations"].items():
            visual = alias.startswith("V")
            if not spans or not re.fullmatch(r"V\d+|E\d+\.\d+", alias):
                raise ReadingUnavailable(_STALE)
            numbers[alias] = []
            for span in spans:
                if visual:
                    doc, gen, version = span["doc_id"], span["generation"], span["version_id"]
                else:
                    doc, gen, version = span["id"], span["index_generation"], span["document_version_id"]
                if doc not in filenames:
                    raise ReadingUnavailable("引用不在当前可见文献范围内，请重新提问。")
                base = dict(id=doc, filename=filenames[doc], index_generation=gen,
                            version_id=version, document_version_id=version)
                source, position = (_visual if visual else _text)(db, span, base)
                key = (doc, gen, version, position)
                if key not in seen:
                    seen[key] = start + len(sources)
                    sources.append(dict(source, citation_number=seen[key]))
                if seen[key] not in numbers[alias]:
                    numbers[alias].append(seen[key])
    except ReadingUnavailable:
        raise
    except (KeyError, ValueError, TypeError, AttributeError, sqlite3.Error) as exc:
        raise ReadingUnavailable(_STALE) from exc
    return sources, numbers
