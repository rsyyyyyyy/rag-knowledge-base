"""First-pass T3 retrieval against the active experiment indexes. No model planning or writes."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
import re
from time import perf_counter

import numpy as np

from child_search import RERANK_DEPTH, LANE_DEPTH, GUARANTEED
from scoped_reading import ReadingUnavailable, _sections, _text_pieces
from search_text import terms
from task_entry import visible

logger = logging.getLogger(__name__)
MMR_WEIGHT = 0.75


def lexical_terms(query, original):
    """Keep the user's spellings of names and quantities, but not document filters."""
    text = re.sub(r'[\w.-]+\.(?:pdf|docx?|txt|md)\b(?=$|[^a-zA-Z0-9])', ' ', original, flags=re.I | re.ASCII)
    text = re.sub(r'第\s*\d+(?:\.\d+)*\s*[章节页]', '', text)
    literals = re.findall(r'[A-Za-z0-9]+(?:[./_-][A-Za-z0-9]+)*', text)
    names = [word for word in literals if any(c.isupper() or c.isdigit() for c in word)]
    chinese = [t for t in terms(text) if len(t) > 1 and '\u3400' <= t[0] <= '\u9fff']
    return list(dict.fromkeys([*query.keywords, *names[:10], *chinese[:8]]))


def _cosines(collection, hits):
    ids = [h["child_id"] for h in hits]
    rows = collection.get(ids=ids, include=["embeddings"])
    vectors = dict(zip(rows["ids"], rows["embeddings"], strict=True))
    matrix = np.asarray([vectors[key] for key in ids], dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError("Invalid child embedding")
    matrix /= norms
    return np.clip(matrix @ matrix.T, 0, 1)


def rank_mmr(hits, similarities, weight=MMR_WEIGHT, diversify=False):
    """Rank a bounded list. Equal scores break in the incoming order. No candidate is pruned."""
    if not hits:
        return []
    field = "rerank_score" if "rerank_score" in hits[0] else "fusion_score"
    scores = np.array([h[field] if h[field] is not None else -i for i, h in enumerate(hits)], dtype=float)
    spread = np.ptp(scores)
    relevance = (scores - scores.min()) / spread if spread else np.ones(len(hits))
    chosen, seen = [], set()
    remaining = list(range(len(hits)))
    while remaining:
        fresh = [i for i in remaining if hits[i]["document_id"] not in seen] if diversify else []
        def merit(i):
            redundancy = max((similarities[i, j] for j in chosen), default=0.0)
            return weight * relevance[i] - (1 - weight) * redundancy
        best = max(fresh or remaining, key=merit)
        hits[best]["mmr_score"] = float(merit(best))
        hits[best]["mmr_rank"] = len(chosen) + 1
        seen.add(hits[best]["document_id"])
        chosen.append(best)
        remaining.remove(best)
    return [hits[i] for i in chosen]


@dataclass
class Batch:
    query: str
    keywords: list
    document_ids: list
    candidates: list
    first: list
    reserve: list
    stats: dict


@dataclass
class Retrieval:
    document_ids: list
    batches: list
    unavailable: list
    sources: list

    def diagnostics(self):
        groups = []
        for batch in self.batches:
            stats = {k: v for k, v in batch.stats.items() if k not in ("rrf", "lanes")}
            groups.append(dict(stats, document_ids=batch.document_ids,
                               first=[h["child_id"] for h in batch.first],
                               reserve_count=len(batch.reserve)))
        return dict(task="T3", groups=groups, unavailable=self.unavailable,
                    retrieved_documents=list(dict.fromkeys(s["id"] for s in self.sources)))


def _batch(index, active, query, question, sections, limit, diversify, use_mmr, mode, depth):
    keywords = lexical_terms(query, question)
    stats = {}
    hits = index.search(query.query, active, depth, mode, keywords=keywords,
                        sections=sections, stats=stats)
    start = perf_counter()
    for rank, hit in enumerate(hits, 1):
        hit["rerank_rank"] = rank
    ordered = hits
    stats["mmr"] = False
    if hits:
        sim = np.zeros((len(hits), len(hits)))
        if use_mmr and len(hits) > 1:
            try:
                sim = _cosines(index.collection, hits)
                stats["mmr"] = True
            except Exception:
                logger.warning("Child vectors unavailable for MMR, preserving relevance order", exc_info=True)
        if stats["mmr"] or diversify:
            ordered = rank_mmr(hits, sim, diversify=diversify)
    stats.update(mmr_ms=round((perf_counter()-start)*1000, 2), diversify=diversify, limit=limit)
    return Batch(query.query, keywords, list(active), hits, ordered[:limit], ordered[limit:], stats)


def _metadata(db, candidates, docs):
    """Keep offsets and object handles in the pool. Load PDF geometry only for selected passages."""
    by_id = {hit["child_id"]: hit for hit in candidates}
    visual = db.execute("SELECT 1 FROM sqlite_master WHERE name='block_visual_links'").fetchone()
    for h in candidates:
        h.update(filename=docs[h["document_id"]]["filename"], objects=[])
    for start in range(0, len(candidates), 400):
        keys = [h["child_id"] for h in candidates[start:start+400]]
        marks = ",".join("?" for _ in keys)
        for key, position, size, parent_size in db.execute(f"""
                SELECT b.id,b.position,b.token_count,p.token_count FROM reading_blocks b
                JOIN reading_blocks p ON b.parent_block_id=p.id AND b.generation=p.generation
                WHERE b.id IN ({marks})""", keys):
            by_id[key].update(position=position, tokens=size, parent_tokens=parent_size)
        if visual:
            for key, oid, kind, number, page, rel in db.execute(f"""
                    SELECT l.block_id,v.id,v.kind,v.number,v.page_index,l.relation
                    FROM block_visual_links l JOIN visual_objects v ON l.object_id=v.id
                    WHERE l.block_id IN ({marks}) ORDER BY v.page_index, v.position""", keys):
                by_id[key]["objects"].append(dict(id=oid, kind=kind, number=number,
                                                 page_index=page, relation=rel))


def merged_intervals(first):
    """Union original intervals, including overlap across parents. Never merge across source chunks."""
    chunks = defaultdict(list)
    for priority, hit in enumerate(first):
        for span in hit["spans"]:
            key = (hit["document_id"], hit["generation"], hit["section_id"], span["chunk_id"])
            chunks[key].append((span["source_start"], span["source_end"], priority))
    results = []
    for key, parts in chunks.items():
        merged = []
        for lo, hi, rank in sorted(parts):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
                merged[-1][2] = min(merged[-1][2], rank)
            else:
                merged.append([lo, hi, rank])
        for lo, hi, rank in merged:
            results.append((rank, key, lo, hi))
    return sorted(results, key=lambda item: item[0])


def _evidence(db, first):
    sources = []
    for rank, (doc, gen, section, chunk), lo, hi in merged_intervals(first):
        row = db.execute("""SELECT c.content,c.metadata,r.page_index FROM indexed_chunks c
            JOIN source_ranges r ON c.id=r.chunk_id AND c.generation=r.generation
            WHERE c.doc_id=? AND c.generation=? AND c.id=? AND r.section_id=?""",
            (doc, gen, chunk, section)).fetchone()
        if not row or not 0 <= lo < hi <= len(row[0]):
            raise ReadingUnavailable("原文范围已失效，请重新检索。")
        text, raw, page = row
        meta = json.loads(raw)
        hit = first[rank]
        if ((meta.get("text_sha256") and sha256(text.encode()).hexdigest() != meta["text_sha256"])
                or (meta.get("version_id") and meta["version_id"] != hit["version_id"])):
            raise ReadingUnavailable("原文版本或内容已变化，请重新检索。")
        source = dict(id=doc, filename=hit["filename"], section_id=section, chunk_id=chunk,
                      version_id=hit["version_id"], document_version_id=hit["version_id"],
                      index_generation=gen, excerpt=text, rects=json.loads(meta.get("rects_json") or "[]"),
                      source_map=json.loads(meta.get("source_map_json") or "[]"),
                      elements=json.loads(meta.get("elements_json") or "[]"))
        if page is not None:
            source["page_index"] = page
        sources.extend(_text_pieces(source, lo, hi, precise=True))
    return sources

def _scope(task, service, scope):
    docs, folders, default = visible(service, scope)
    ids = task.target.document_ids
    wanted = set(task.target.folder_ids)
    if set(ids) - docs.keys() or wanted - {f["id"] for f in folders}:
        raise ReadingUnavailable("指定文献或文件夹不在当前范围内，请重新选择。")
    selected = {k: docs[k] for k in (ids or docs)
                if not wanted or (docs[k].get("folder_id") or default) in wanted}
    if not selected:
        raise ReadingUnavailable("当前范围没有文献，请重新选择。")
    return selected, service._active(selected)


def _section_ids(catalog, docs, active, section):
    if not section:
        return None
    result = set()
    with catalog.connect() as db:
        for key, (gen, version) in active.items():
            rows = db.execute("""SELECT id,title,parent_id FROM document_sections
                    WHERE generation=? AND doc_id=? AND version_id=? ORDER BY position""",
                    (gen, key, version)).fetchall()
            result.update(_sections(rows, "section", section, docs[key]["filename"]))
    return result


def execute_t3(task, service, scope, *, original=None, use_mmr=None, mode="hybrid", depth=RERANK_DEPTH):
    """Execute validated first-stage queries. Keep the reserve only for the lifetime of this request."""
    if task.type != "T3" or task.status != "ready":
        raise ValueError("Expected a ready T3 task")
    if not 2 * GUARANTEED <= depth <= 2 * LANE_DEPTH:
        raise ValueError("Invalid candidate pool size")
    if use_mmr is None:
        use_mmr = os.getenv("RAG_T3_MMR", "1") == "1"
    if mode == "multilevel":
        mode = "hybrid"
    with service.ingestion.index_lock:
        docs, active = _scope(task, service, scope)
    unavailable = [docs[k]["filename"] for k in docs if k not in active]
    if not active or (task.target.document_ids and unavailable):
        raise ReadingUnavailable("以下文献还没有可用的正文索引，请检查处理状态。" + "、".join(unavailable))
    separate = task.coverage == "per_document"
    batches = []
    for i, key in enumerate(docs if separate else [None]):
        if key is not None and key not in active:
            continue
        selected = {key: active[key]} if separate else active
        query = task.queries[i if task.target.document_ids else 0]
        sections = _section_ids(service.catalog, docs, selected, query.section)
        if separate:
            limit = 3 if task.target.document_ids or len(active) <= 4 else 2
        else:
            limit = 4 if len(active) == 1 else 6
        batches.append(_batch(service.ingestion.child_index, selected, query, original or task.question,
                              sections, limit, task.diversify_documents, use_mmr, mode, depth))
    # Re-check before exposing any result. An upload, move or replacement can run during inference.
    with service.ingestion.index_lock:
        now, current = _scope(task, service, scope)
        if current != active or now.keys() != docs.keys():
            raise ReadingUnavailable("检索期间文献范围或版本发生变化，请重新提问。")
        with service.catalog.connect() as db:
            _metadata(db, [h for b in batches for h in b.candidates], now)
            sources = _evidence(db, [h for b in batches for h in b.first])
    return Retrieval(list(docs), batches, unavailable, sources)
