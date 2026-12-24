"""Experiment only. All offsets are half-open Unicode character ranges.

Each generation has one logical stream: original passages joined with one LF.
PDF geometry remains in indexed_chunks. Overlapping blocks never own geometry.
"""
import hashlib
import json
import re
from itertools import groupby

from pdf_evidence import token_count, tokenizer

VERSION = "hierarchy-v2-sentences"
PARENT = (1536, 128)
CHILD = (256, 32)
BOUNDARIES = (re.compile(r"\n\n+"), re.compile(r"[。！？]|[.!?](?=\s)"),
              re.compile(r"\n"), re.compile(r"\s+"))


# PDF line wraps are not sentence breaks. Keep closing punctuation with its sentence.
ENDING = re.compile(r"""(?:[。！？]+|[.!?]+(?=["'”’）)\]]*(?:\s|$)))["'”’）)\]]*""")
ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|figs?|eqs?|refs?|sec|dr|mr|mrs|prof|vs|approx|no|vol|pp)|"
    r"\b(?:[a-z]\.)+[a-z]|\b[A-Z])\.$", re.I)


def sentence_units(text, limit):
    """Original character offsets and eligibility for whole-sentence overlap."""
    start = 0
    last_content = len(text.rstrip())
    for match in ENDING.finditer(text):
        end = match.end()
        if match[0] == "." and ABBREVIATION.search(text[max(start, end-24):end]):
            continue
        if end >= last_content:
            end = len(text)
        yield from split_unit(text, start, end, limit, True)
        start = end
    if start < len(text):
        yield from split_unit(text, start, len(text), limit, False)


def split_unit(text, start, end, limit, complete):
    value = text[start:end]
    if token_count(value) <= limit:
        if value.strip():
            yield start, end, complete
        return
    # Long sentences, tables and punctuation-free passages cannot fit intact.
    # Never repeat one of their fragments as context.
    for a, b in fragment_windows(value, limit):
        yield start+a, start+b, False


def pack(text, units, limit, overlap):
    """Greedy sentence packing. Reuse a suffix only if the next unit also fits."""
    i = 0
    while i < len(units):
        start, end, _ = units[i]
        j = i + 1
        while j < len(units) and token_count(text[start:units[j][1]]) <= limit:
            end = units[j][1]
            j += 1
        yield start, end
        if j == len(units):
            return
        k = j
        while k > i+1:
            left, _, complete = units[k-1]
            if (not complete or token_count(text[left:end]) > overlap
                    or token_count(text[left:units[j][1]]) > limit):
                break
            k -= 1
        i = k


def windows(text, limit, overlap):
    if not 0 <= overlap < limit // 2:
        raise ValueError("Invalid overlap")
    yield from pack(text, list(sentence_units(text, limit)), limit, overlap)


def grouped_blocks(text):
    """Pack children once per section so parent boundaries cannot split a child."""
    units = list(sentence_units(text, CHILD[0]))
    children = list(pack(text, units, *CHILD))
    previous = {end: start for start, end, complete in units if complete}
    i = 0
    while i < len(children):
        start, end = children[i]
        # Extend the parent's context without indexing any child a second time.
        if i:
            boundary = children[i-1][1]
            while start in previous and token_count(text[previous[start]:boundary]) <= PARENT[1]:
                start = previous[start]
        j = i + 1
        while j < len(children) and token_count(text[start:children[j][1]]) <= PARENT[0]:
            end = children[j][1]
            j += 1
        yield start, end, children[i:j]
        i = j


def fragment_windows(text, limit):
    start = 0
    enc = tokenizer()
    while start < len(text):
        # Work on a bounded prefix even for very long sections. Ignore an
        # incomplete last UTF-8 code point, never insert replacement characters.
        sample = text[start:start + limit * 8]
        ids = enc.encode(sample, disallowed_special=())
        end = start + len(enc.decode(ids[:limit], errors="ignore"))
        if end < len(text):
            for pattern in BOUNDARIES:
                matches = list(pattern.finditer(text, start + (end-start)*3//4, end))
                if matches:
                    end = matches[-1].end()
                    break
        while end > start and token_count(text[start:end]) > limit:
            end -= 1
        if end <= start:
            raise ValueError("Token budget cannot fit one character")
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = end


def installed(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='reading_blocks'").fetchone()


def install(db):
    """Run inside an experiment-only transaction. No changes to existing indexes."""
    for sql in (
        """CREATE TABLE IF NOT EXISTS source_ranges(
            chunk_id TEXT PRIMARY KEY, generation TEXT NOT NULL, section_id TEXT NOT NULL,
            start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, page_index INTEGER,
            CHECK(start_char < end_char), UNIQUE(generation, start_char))""",
        "CREATE INDEX IF NOT EXISTS ranges_by_section ON source_ranges(section_id,start_char)",
        """CREATE TABLE IF NOT EXISTS reading_blocks(
            id TEXT PRIMARY KEY, generation TEXT NOT NULL, section_id TEXT NOT NULL,
            parent_block_id TEXT, position INTEGER NOT NULL, start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL, page_start INTEGER, page_end INTEGER,
            token_count INTEGER NOT NULL, content TEXT NOT NULL,
            CHECK(end_char > start_char AND token_count > 0),
            CHECK(token_count <= CASE WHEN parent_block_id IS NULL THEN 1536 ELSE 256 END))""",
        "CREATE INDEX IF NOT EXISTS blocks_section ON reading_blocks(section_id,start_char)",
        "CREATE INDEX IF NOT EXISTS blocks_parent ON reading_blocks(parent_block_id,position)",
        """CREATE TABLE IF NOT EXISTS hierarchy_versions(
            generation TEXT PRIMARY KEY, version TEXT NOT NULL, source_count INTEGER NOT NULL)""",
        """CREATE TRIGGER IF NOT EXISTS drop_section_blocks AFTER DELETE ON document_sections
           BEGIN
              DELETE FROM reading_blocks WHERE section_id=OLD.id;
              DELETE FROM source_ranges WHERE section_id=OLD.id;
              DELETE FROM hierarchy_versions WHERE generation=OLD.generation;
           END""",
        """CREATE VIEW IF NOT EXISTS block_source_spans AS
            SELECT b.id AS block_id, r.chunk_id, r.page_index,
                   max(b.start_char,r.start_char)-b.start_char AS block_start,
                   min(b.end_char,r.end_char)-b.start_char AS block_end,
                   max(b.start_char,r.start_char)-r.start_char AS source_start,
                   min(b.end_char,r.end_char)-r.start_char AS source_end
            FROM reading_blocks b JOIN source_ranges r
              ON b.section_id=r.section_id AND b.generation=r.generation
             AND b.start_char < r.end_char AND r.start_char < b.end_char""",
    ):
        db.execute(sql)
    for gen, count in db.execute("""
            SELECT a.generation,s.chunk_count FROM active_indexes a
            JOIN section_index_versions s USING(generation)
            LEFT JOIN hierarchy_versions h USING(generation)
            WHERE h.version IS NULL OR h.version<>? OR h.source_count<>s.chunk_count
            """, (VERSION,)).fetchall():
        rebuild(db, gen, count)


def rebuild(db, generation, count):
    rows = db.execute("""
        SELECT p.section_id,c.id,c.content,json_extract(c.metadata,'$.page_index')
        FROM section_passages p JOIN indexed_chunks c
          ON c.id=p.chunk_id AND c.generation=p.generation
        WHERE p.generation=? ORDER BY p.position""", (generation,)).fetchall()
    if len(rows) != count:
        raise ValueError("Section mapping incomplete")
    for table in ("source_ranges", "reading_blocks", "hierarchy_versions"):
        db.execute(f"DELETE FROM {table} WHERE generation=?", (generation,))
    cursor = 0
    for section, group in groupby(rows, key=lambda row: row[0]):
        parts = list(group)
        text = "\n".join(row[2] for row in parts)
        base = cursor
        ranges = []
        for _, chunk, content, page in parts:
            if content:
                ranges.append((chunk, generation, section, cursor, cursor+len(content), page))
            cursor += len(content) + 1
        db.executemany("INSERT INTO source_ranges VALUES (?,?,?,?,?,?)", ranges)

        def add(start, end, position, parent=None):
            value = text[start:end]
            lo, hi = base + start, base + end
            pages = [page for _, _, _, a, b, page in ranges if page is not None and a < hi and lo < b]
            key = json.dumps([VERSION, generation, section, parent, lo, hi])
            block = "block_" + hashlib.sha256(key.encode()).hexdigest()[:32]
            db.execute("INSERT INTO reading_blocks VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                block, generation, section, parent, position, lo, hi, min(pages, default=None),
                max(pages, default=None), token_count(value), value))
            return block

        for pos, (start, end, children) in enumerate(grouped_blocks(text)):
            parent = add(start, end, pos)
            for i, (a, b) in enumerate(children):
                add(a, b, i, parent)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='child_fts'").fetchone():
        from child_search import index_terms
        index_terms(db, generation)
    db.execute("INSERT INTO hierarchy_versions VALUES (?,?,?)", (generation, VERSION, count))


def read_block(db, doc_id, block_id):
    """Only expose a block from the requested paper's current index."""
    result = db.execute("""
        SELECT b.*,s.title AS section_title,s.doc_id,s.version_id FROM reading_blocks b
        JOIN document_sections s ON b.section_id=s.id AND b.generation=s.generation
        JOIN active_indexes a ON a.doc_id=s.doc_id AND a.generation=b.generation
                              AND a.version_id=s.version_id
        WHERE s.doc_id=? AND b.id=?""", (doc_id, block_id))
    row = result.fetchone()
    if not row:
        raise LookupError("Unknown or stale block")
    return dict(zip((field[0] for field in result.description), row))


def resolve_span(db, doc_id, block_id, start=0, end=None):
    """Map a runtime citation to ordered, page-local evidence, without text search."""
    from evidence_grounding import range_span

    block = read_block(db, doc_id, block_id)
    if end is None:
        end = len(block["content"])
    if not 0 <= start < end <= len(block["content"]):
        raise ValueError("Invalid citation range")
    result = []
    for chunk, a, b, origin, content, raw in db.execute("""
        SELECT x.chunk_id,x.block_start,x.block_end,x.source_start,c.content,c.metadata
        FROM block_source_spans x JOIN indexed_chunks c ON c.id=x.chunk_id
        WHERE x.block_id=? AND c.generation=? AND x.block_start<? AND x.block_end>?
        ORDER BY x.block_start""", (block_id, block["generation"], end, start)):
        lo, hi = max(start, a), min(end, b)
        left, right = origin + lo - a, origin + hi - a
        if content[left:right] != block["content"][lo:hi]:
            raise ValueError("Source range mismatch")
        if not content[left:right].strip():
            continue
        meta = json.loads(raw)
        source = dict(id=doc_id, chunk_id=chunk, filename=meta.get("filename"),
                      document_version_id=block["version_id"], version_id=meta.get("version_id"),
                      index_generation=block["generation"], section_id=block["section_id"],
                      text_sha256=meta.get("text_sha256"), excerpt=content,
                      source_map=json.loads(meta.get("source_map_json") or "[]"),
                      elements=json.loads(meta.get("elements_json") or "[]"),
                      rects=json.loads(meta.get("rects_json") or "[]"))
        if meta.get("page_index") is not None:
            source["page_index"] = meta["page_index"]
        evidence = range_span(source, left, right)
        if not evidence:
            raise ValueError("Stale source or invalid text hash")
        evidence.pop("source_map")
        evidence.pop("elements")
        result.append({**evidence, "block_start": lo, "block_end": hi})
    if not result:
        raise ValueError("No original text in selection")
    return result
