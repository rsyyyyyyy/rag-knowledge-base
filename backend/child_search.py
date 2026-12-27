"""Experiment-only child retrieval. No database or model is opened on import."""
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from time import perf_counter

from search_text import index_text, match_expression, terms

COLLECTION = "hierarchy_children_bge_small_en_v15_v2_sentences"
RRF_K = 60
RERANK_DEPTH = 16
LANE_DEPTH = 30
GUARANTEED = 3
logger = logging.getLogger(__name__)

# Only active children are visible, even if an interrupted vector update left stale IDs.
CHILDREN = """
    SELECT b.id, s.doc_id, b.generation, b.section_id, b.parent_block_id,
           b.page_start, b.page_end, b.content, s.title, s.version_id,
           b.start_char, b.end_char
    FROM reading_blocks b JOIN document_sections s
      ON s.id=b.section_id AND s.generation=b.generation
    JOIN active_indexes a ON a.generation=b.generation AND a.doc_id=s.doc_id
      AND a.version_id=s.version_id
    WHERE b.parent_block_id IS NOT NULL
"""


def index_terms(db, generation=None):
    """Index missing children inside the caller's publication transaction."""
    sql = """
        SELECT b.rowid,b.id,b.content,s.title FROM reading_blocks b
        JOIN document_sections s ON s.id=b.section_id AND s.generation=b.generation
        LEFT JOIN child_fts f ON b.rowid=f.rowid
        WHERE b.parent_block_id IS NOT NULL AND f.rowid IS NULL"""
    rows = db.execute(sql + (" AND b.generation=?" if generation else ""),
                      (generation,) if generation else ()).fetchall()
    db.executemany("INSERT INTO child_fts(rowid,child_id,body,heading) VALUES (?,?,?,?)",
                   ((i, key, index_text(text), index_text(title)) for i, key, text, title in rows))


def prepare_fts(db):
    db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS child_fts USING fts5(
        child_id UNINDEXED,body,heading)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS remove_child_terms AFTER DELETE ON reading_blocks
        WHEN OLD.parent_block_id IS NOT NULL BEGIN
          DELETE FROM child_fts WHERE rowid=OLD.rowid;
        END""")
    index_terms(db)


def keyword_expression(keywords):
    """Match phrases and their components. Only tokenizer output goes into FTS syntax."""
    phrases, words = [], []
    for keyword in keywords:
        tokens = list(terms(keyword))[:12]
        if len(tokens) > 1:
            phrases.append(" ".join(tokens))
        words.extend(tokens)
    return " OR ".join(f'"{token}"' for token in dict.fromkeys(phrases + words[:48]))


def shortlist(hits, depth=RERANK_DEPTH):
    """Reserve each lane's top three, then fill in RRF order, retaining the true RRF rank."""
    head = [h for h in hits if min(h["rank_signals"].values()) <= GUARANTEED]
    kept = {h["child_id"] for h in head}
    head.extend(h for h in hits if h["child_id"] not in kept)
    return sorted(head[:depth], key=lambda h: h["rrf_rank"])


class ChildIndex:
    def __init__(self, catalog, collection, embed, translate=None, rerank=None):
        self.catalog = catalog
        self.collection = collection
        self.embed = embed
        self.translate = translate
        self.rerank = rerank
        self.lock = Lock()
        self.query_vector = lru_cache(maxsize=64)(lambda q: list(embed.embed_query([q]))[0])

    def sync(self, doc_id=None):
        """Reconcile child vectors only. Unchanged IDs need no embedding work."""
        with self.lock, self.catalog.connect() as db:
            sql = CHILDREN + (" AND s.doc_id=?" if doc_id else "")
            rows = db.execute(sql, (doc_id,) if doc_id else ()).fetchall()
            where = {"doc_id": doc_id} if doc_id else None
            existing = set(self.collection.get(where=where, include=[])["ids"])
            missing = [row for row in rows if row[0] not in existing]
            for start in range(0, len(missing), 48):
                batch = missing[start:start+48]
                vectors = self.embed([f"{r[8]}\n{r[7]}" for r in batch])
                self.collection.upsert(
                    ids=[r[0] for r in batch], documents=[r[7] for r in batch],
                    embeddings=list(vectors), metadatas=[
                        dict(doc_id=r[1], index_generation=r[2], section_id=r[3],
                             parent_block_id=r[4], version_id=r[9]) for r in batch])
            stale = sorted(existing.difference(row[0] for row in rows))
            for start in range(0, len(stale), 512):
                self.collection.delete(ids=stale[start:start+512])
            return {"active": len(rows), "embedded": len(missing), "removed": len(stale)}

    def _vector(self, query, generations, limit, sections=None):
        where = {"index_generation": {"$in": generations}}
        if sections is not None:
            where = {"$and": [where, {"section_id": {"$in": sorted(sections)}}]}
        hits = self.collection.query(
            query_embeddings=[self.query_vector(query)], n_results=limit,
            where=where, include=["distances"])
        return dict(zip(hits["ids"][0], hits["distances"][0], strict=True))

    @staticmethod
    def _lexical(db, query, generations, limit, sections=None, keywords=None):
        expression = match_expression(query) if keywords is None else keyword_expression(keywords)
        if not expression:
            return {}
        clause, params = "", [expression, *generations]
        if sections is not None:
            clause = f" AND b.section_id IN ({','.join('?' for _ in sections)})"
            params.extend(sections)
        return dict(db.execute(f"""
            SELECT b.id,bm25(child_fts,0,1,0.35) AS score
            FROM child_fts JOIN reading_blocks b ON b.rowid=child_fts.rowid AND b.id=child_fts.child_id
            WHERE child_fts MATCH ? AND b.generation IN ({','.join('?' for _ in generations)}) {clause}
            ORDER BY score,b.id LIMIT ?
        """, (*params, limit)))

    def search(self, question, active, limit, mode="hybrid", *, use_rerank=True,
               keywords=None, sections=None, stats=None):
        """Rank only in-scope children. Never treat a distance or RRF score as confidence."""
        query = question.strip()
        if not active or not query or limit <= 0 or (sections is not None and not sections):
            return []
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError("Unknown child retrieval mode")
        original = query
        planned = keywords is not None
        if self.translate and not planned:
            try:
                query = self.translate(original) or original
            except Exception:
                logger.warning("Local translation failed, using original query", exc_info=True)
        lexical_query = query if query == original else query + " " + original
        generations = [g for g, _ in active.values()]
        pool = LANE_DEPTH if planned else min(300, max(20, limit * 3))
        started = perf_counter()
        lexical, vector = {}, {}
        with self.catalog.connect() as db:
            if mode == "hybrid":
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(self._vector, query, generations, pool, sections)
                    lexical = self._lexical(db, lexical_query, generations, pool, sections, keywords)
                    try:
                        vector = future.result()
                    except Exception:
                        if not lexical:
                            raise
                        logger.warning("Vector search unavailable, using BM25", exc_info=True)
            elif mode == "vector":
                vector = self._vector(query, generations, pool, sections)
            else:
                lexical = self._lexical(db, lexical_query, generations, pool, sections, keywords)
            if stats is not None:
                stats.update(vector_count=len(vector), lexical_count=len(lexical),
                             recall_ms=round((perf_counter()-started)*1000, 2))
            ranks = {}
            for lane, scores in (("lexical", lexical), ("vector", vector)):
                for rank, key in enumerate(scores, 1):
                    ranks.setdefault(key, {})[lane] = rank
            if not ranks:
                return []
            fused = {key: sum(1 / (RRF_K + r) for r in lanes.values()) for key, lanes in ranks.items()}
            ordered = sorted(ranks, key=lambda k: (-fused[k], min(ranks[k].values()),
                                                    ranks[k].get("lexical", pool+1), k))
            marks = ",".join("?" for _ in ordered)
            rows = {row[0]: row for row in db.execute(CHILDREN + f" AND b.id IN ({marks})", ordered)}
            rerank = self.rerank if use_rerank and mode == "hybrid" else None
            depth = limit if planned else RERANK_DEPTH
            collect = max(limit, depth) if rerank else limit
            results = []
            for key in ordered:
                row = rows.get(key)
                if (not row or active.get(row[1]) != (row[2], row[9])
                        or sections is not None and row[3] not in sections):
                    continue
                results.append(dict(retrieval_query=query, child_id=key, document_id=row[1], generation=row[2],
                                    section_id=row[3], parent_block_id=row[4], page_start=row[5],
                                    page_end=row[6], content=row[7], section_title=row[8], version_id=row[9],
                                    start_char=row[10], end_char=row[11], rank_signals=ranks[key],
                                    fusion_score=fused[key] if mode == "hybrid" else None,
                                    distance=vector.get(key), bm25=lexical.get(key)))
                if not planned and len(results) == collect:
                    break
            if planned:
                for rank, hit in enumerate(results, 1):
                    hit["rrf_rank"] = rank
                if stats is not None:
                    stats["fused_count"] = len(results)
                    stats["lanes"] = {
                        lane: [h["child_id"] for h in sorted(
                            (h for h in results if lane in h["rank_signals"]),
                            key=lambda h: h["rank_signals"][lane])]
                        for lane in ("vector", "lexical")}
                    stats["rrf"] = [h["child_id"] for h in results]
                results = shortlist(results, depth)
            scoring = perf_counter()
            if rerank and len(results) > 1:
                # Only score the validated head. Keep the tail in RRF order for broad searches.
                head = results[:depth]
                try:
                    scores = [float(s) for s in rerank(query, head)]
                    if len(scores) != len(head) or not all(map(math.isfinite, scores)):
                        raise ValueError("Invalid cross-encoder scores")
                    for rank, (hit, score) in enumerate(zip(head, scores), 1):
                        hit.setdefault("rrf_rank", rank)
                        hit["rerank_score"] = score
                    results[:len(head)] = sorted(head, key=lambda h: -h["rerank_score"])
                except Exception:
                    logger.warning("Child reranking unavailable, keeping RRF order", exc_info=True)
            if stats is not None:
                stats.update(rerank_ms=round((perf_counter()-scoring)*1000, 2),
                             reranked=bool(results and "rerank_score" in results[0]))
            results = results[:limit]
            if results:
                selected = {item["child_id"]: item for item in results}
                for item in results:
                    item["spans"] = []
                marks = ",".join("?" for _ in selected)
                for key, chunk, page, a, b, left, right in db.execute(f"""
                    SELECT block_id,chunk_id,page_index,block_start,block_end,source_start,source_end
                    FROM block_source_spans WHERE block_id IN ({marks}) ORDER BY block_start
                """, list(selected)):
                    selected[key]["spans"].append(dict(chunk_id=chunk, page_index=page,
                        block_start=a, block_end=b, source_start=left, source_end=right))
            return results
