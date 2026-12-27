"""Experiment-only, version-pinned visual material and links into the immutable text index."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from queue import Queue
from threading import Event, Thread
import json
import logging
import re

import pdfplumber

from pdf_evidence import pdf_version
from visual_material import material
from visual_reading import _CAPTION, _SCAN_PAGES, _regions, _visible_page

logger = logging.getLogger(__name__)
VERSION = "visual-2"
NUMBER = r"[A-Z]?\d+(?:[.-]\d+)*|[IVXLCDM]+"
REFERENCE = re.compile(
    rf"(?<![a-z])(?P<kind>fig(?:ure)?\.?|table|eq(?:uation)?\.?|图|表|公式|式)\s*"
    rf"[（(]?\s*(?P<num>{NUMBER})(?![a-z0-9]|\.\d)[）)]?", re.I)
EQ_NUMBER = re.compile(rf"[（(]\s*({NUMBER})\s*[）)]\s*$", re.I)


def install(db):
    for sql in (
        """CREATE TABLE IF NOT EXISTS visual_manifests(
            generation TEXT PRIMARY KEY, doc_id TEXT NOT NULL, version_id TEXT NOT NULL,
            extractor TEXT NOT NULL, page_count INTEGER NOT NULL, skipped TEXT NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS visual_objects(
            id TEXT PRIMARY KEY, generation TEXT NOT NULL, page_index INTEGER NOT NULL,
            position INTEGER NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL,
            number TEXT, rect TEXT NOT NULL, estimated INTEGER NOT NULL,
            format TEXT NOT NULL, content TEXT NOT NULL, UNIQUE(generation,page_index,position))""",
        """CREATE TABLE IF NOT EXISTS visual_links(
            object_id TEXT NOT NULL, section_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
            relation TEXT NOT NULL, start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
            PRIMARY KEY(object_id,chunk_id,relation,start_char))""",
        "CREATE INDEX IF NOT EXISTS visual_sections ON visual_links(section_id,chunk_id)",
        """CREATE VIEW IF NOT EXISTS block_visual_links AS
           SELECT DISTINCT b.id block_id, l.object_id, l.relation FROM reading_blocks b
           JOIN visual_links l ON b.section_id=l.section_id AND b.start_char<l.end_char
             AND b.end_char>l.start_char""",
        """CREATE TRIGGER IF NOT EXISTS visual_retire AFTER DELETE ON hierarchy_versions
           BEGIN
             DELETE FROM visual_links WHERE object_id IN
                 (SELECT id FROM visual_objects WHERE generation=OLD.generation);
             DELETE FROM visual_objects WHERE generation=OLD.generation;
             DELETE FROM visual_manifests WHERE generation=OLD.generation;
           END""",
    ):
        db.execute(sql)


def _number(hit):
    if hit["kind"] == "formula":
        m = EQ_NUMBER.search(hit["label"])
        return m[1].upper() if m else None
    m = _CAPTION.match(hit["label"])
    return m[2].upper() if m else None


def _inside(rect, box):
    x, y, r, b = rect
    left, top, right, bottom = box
    return (left <= (x+r)/2 <= right and top <= (y+b)/2 <= bottom
            and min(r, right)-max(x, left) >= .88*(r-x))


def links(rows, hits):
    """A physical line can be masked. A mention never masks the referring prose."""
    by_page, by_name = defaultdict(list), defaultdict(list)
    for h in hits:
        by_page[h["page_index"]].append(h)
        if h["number"]:
            by_name[h["kind"], h["number"]].append(h)
    anchors = {}
    located = set()
    for section, chunk, start, page, text, lines in rows:
        regions = by_page.get(page, ())
        for line in lines:
            rect = line["rect"]
            a, b = line["start"], line["end"]
            fragment = text[a:b]
            for h in regions:
                if _inside(rect, h["rect"]):
                    located.add(h["id"])
                    yield h["id"], section, chunk, "inside", start+a, start+b
                    break
                x, y = h["rect"][:2]
                distance = abs(rect[1]-y) + .25*abs(rect[0]-x)
                if h["id"] not in anchors or anchors[h["id"]][0] > distance:
                    anchors[h["id"]] = (distance, section, chunk, start+a, start+b)
            else:
                for match in REFERENCE.finditer(fragment):
                    prefix = match["kind"].lower()
                    kind = ("figure" if prefix.startswith(("fig", "图")) else
                            "table" if prefix in ("表", "table") else "formula")
                    found = by_name[kind, match["num"].upper()]
                    if len(found) == 1:
                        # A panel reference is not evidence for the entire multi-panel figure.
                        panel = re.match(r"(?:\.[a-z]\b|\([a-z]\))", fragment[match.end():], re.I)
                        yield (found[0]["id"], section, chunk, "panel" if panel else "mention",
                               start+a+match.start(), start+a+match.end())
    for key, (_, section, chunk, a, b) in anchors.items():
        if key not in located:
            yield key, section, chunk, "nearby", a, b


def scan(path, generation):
    hits, skipped = [], []
    with pdfplumber.open(path) as pdf:
        count = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            try:
                detected = _regions(page, i, path)
                visible = _visible_page(page)
                for pos, h in enumerate(detected):
                    try:
                        fmt, text = material(visible, h)
                    except Exception:
                        logger.warning("Unreadable region on page %s", i+1, exc_info=True)
                        fmt, text = "unavailable", ""
                    key = f"{generation}/{VERSION}/{i}/{pos}"
                    hits.append(dict(h, id="obj_"+sha256(key.encode()).hexdigest()[:32],
                                     number=_number(h), position=pos, format=fmt if text else "unavailable",
                                     content=text))
            except Exception:
                logger.warning("Visual extraction failed on page %s", i+1, exc_info=True)
                skipped.append(i)
            finally:
                page.close()
    return count, hits, skipped


class VisualIndex:
    def __init__(self, catalog):
        self.catalog = catalog
        self.queue = Queue()
        self.worker = None
        self.stopping = Event()

    def prepare(self):
        with self.catalog.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='hierarchy_versions'").fetchone():
                raise RuntimeError("Requires the isolated reading hierarchy")
            install(db)

    def pending(self):
        with self.catalog.connect() as db:
            return [doc for doc, in db.execute("""
                SELECT a.doc_id FROM active_indexes a JOIN document_versions v USING(doc_id,version_id)
                LEFT JOIN visual_manifests m ON m.generation=a.generation
                WHERE lower(v.path) LIKE '%.pdf' AND
                   (m.generation IS NULL OR m.extractor<>? OR m.skipped<>'[]')
                ORDER BY a.doc_id""", (VERSION,))]

    def build(self, doc):
        with self.catalog.connect() as db:
            row = db.execute("""
                SELECT a.generation,a.version_id,v.path FROM active_indexes a
                JOIN document_versions v USING(doc_id,version_id)
                JOIN hierarchy_versions hv ON hv.generation=a.generation
                WHERE a.doc_id=?""", (doc,)).fetchone()
            if not row:
                return
            generation, version, raw = row
            path = Path(raw)
            if path.suffix.lower() != ".pdf":
                return
            if path.resolve().parent != self.catalog.directory.resolve() / "uploads" or pdf_version(path) != version:
                raise ValueError("Original outside library or wrong version")
            if db.execute("""SELECT 1 FROM visual_manifests WHERE generation=? AND extractor=?
                             AND skipped='[]'""", (generation, VERSION)).fetchone():
                return
        count, hits, skipped = scan(path, generation)
        if pdf_version(path) != version:
            raise ValueError("PDF changed during scan")
        with self.catalog.connect() as db, db:
            rows = db.execute("""
                SELECT r.section_id,c.id,r.start_char,r.page_index,c.content,
                       json_extract(c.metadata,'$.source_map_json')
                FROM source_ranges r JOIN indexed_chunks c ON r.chunk_id=c.id
                WHERE r.generation=? ORDER BY r.start_char""", (generation,))
            connections = list(links(((*row[:5], json.loads(row[5] or "[]")) for row in rows), hits))
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("""SELECT 1 FROM active_indexes WHERE doc_id=? AND version_id=?
                                 AND generation=?""", (doc, version, generation)).fetchone():
                return
            db.execute("""DELETE FROM visual_links WHERE object_id IN
                        (SELECT id FROM visual_objects WHERE generation=?)""", (generation,))
            db.execute("DELETE FROM visual_objects WHERE generation=?", (generation,))
            db.executemany("INSERT INTO visual_objects VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                (h["id"], generation, h["page_index"], h["position"], h["kind"], h["label"],
                 h["number"], json.dumps(h["rect"]), int(h["estimated"]), h["format"], h["content"])
                for h in hits))
            db.executemany("INSERT OR IGNORE INTO visual_links VALUES (?,?,?,?,?,?)", connections)
            db.execute("INSERT OR REPLACE INTO visual_manifests VALUES (?,?,?,?,?,?)",
                       (generation, doc, version, VERSION, count, json.dumps(skipped)))
        return len(hits), len(connections), skipped

    def discover(self, doc, version, offset):
        with self.catalog.connect() as db:
            row = db.execute("""SELECT generation,page_count,skipped FROM visual_manifests
                JOIN active_indexes USING(doc_id,version_id,generation)
                WHERE doc_id=? AND version_id=? AND extractor=?""", (doc, version, VERSION)).fetchone()
            if not row or not 0 <= offset < row[1]:
                return None
            gen, count, skipped = row
            end = min(count, offset+_SCAN_PAGES)
            if any(offset <= i < end for i in json.loads(skipped)):
                return None
            regions = [dict(kind=k, label=l, rect=json.loads(r), page_index=i, estimated=bool(e))
                       for k, l, r, i, e in db.execute("""
                        SELECT kind,label,rect,page_index,estimated FROM visual_objects
                        WHERE generation=? AND page_index>=? AND page_index<?
                        ORDER BY page_index,position""", (gen, offset, end))]
            return dict(page_count=count, regions=regions, skipped=[], next_offset=end if end<count else None)

    def start(self):
        self.prepare()
        self.stopping.clear()
        for doc in self.pending():
            self.enqueue(doc)
        self.worker = Thread(target=self._run, name="visual-index", daemon=True)
        self.worker.start()

    def enqueue(self, doc):
        self.queue.put(doc)

    def _run(self):
        while (doc := self.queue.get()) is not None and not self.stopping.is_set():
            try:
                self.build(doc)
            except Exception:
                logger.exception("Visual indexing failed for %s. Will retry on startup.", doc)

    def stop(self):
        if self.worker:
            self.stopping.set()
            self.queue.put(None)
            self.worker.join()
            self.queue = Queue()
            self.worker = None
