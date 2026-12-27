"""Bounded T3 re-search, with two independent scopes and one shared scorer."""
import logging
import math
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from child_search import LANE_DEPTH, RRF_K
from t3_retrieval import _cosines, lexical_terms, rank_mmr

logger = logging.getLogger(__name__)
FULL_DEPTH = 20
PRIORITY_DEPTH = 10


def _recall(index, active, allowed, query, words, seen, depth, stats):
    # Pay the query embedding cost once via ChildIndex.query_vector's LRU.
    # Oversample to keep already-read hits from consuming the scoring budget.
    hits = index.search(query, active, min(2 * LANE_DEPTH, depth + len(seen)),
                        "hybrid", use_rerank=False, sections=allowed, keywords=words, stats=stats)
    fresh = {}
    for hit in hits:
        if (active.get(hit["document_id"]) != (hit["generation"], hit["version_id"])
                or (allowed is not None and hit["section_id"] not in allowed)):
            raise ValueError("Re-search returned evidence outside the pinned scope")
        key = hit["child_id"]
        if key not in seen and len(fresh) < depth:
            fresh.setdefault(key, hit)
    stats["unread_count"] = len(fresh)
    return fresh


def _scoring(index, query, unique, stats):
    start = perf_counter()
    scores = {}
    if unique and index.rerank:
        try:
            values = [float(s) for s in index.rerank(query, list(unique.values()))]
            if len(values) != len(unique) or not all(map(math.isfinite, values)):
                raise ValueError("Invalid cross-encoder scores")
            scores = dict(zip(unique, values))
        except Exception:
            logger.warning("Shared re-ranking unavailable, using RRF", exc_info=True)
    stats.update(rerank_ms=round((perf_counter()-start)*1000, 2),
                 reranked=bool(scores), scored=len(scores))
    return scores


def _reserve_leaders(ordered, full, priority, limit):
    """At the cutoff, guarantee both independent leaders when two slots exist."""
    if limit < 2 or not full or not priority or len(ordered) <= limit:
        return
    leaders = {full[0]["child_id"], priority[0]["child_id"]}
    top = {h["child_id"] for h in ordered[:limit]}
    missing = leaders - top
    if not missing:
        return
    # Replace the lowest-ranked non-leaders. Preserve MMR order within both groups.
    replace = [h["child_id"] for h in reversed(ordered[:limit]) if h["child_id"] not in leaders]
    top = (top - set(replace[:len(missing)])) | missing
    ordered.sort(key=lambda h: h["child_id"] not in top)
    for rank, hit in enumerate(ordered, 1):
        hit["unconstrained_mmr_rank"] = hit["mmr_rank"]
        hit["mmr_rank"] = rank


def search_variants(index, active, sections, priority, query, keywords, original, seen, limit=3):
    """Return ({full, priority, combined}, diagnostics) without executing further tools.

    Each list contains the complete ranked shortlist. The caller takes [:limit].
    'full' means the user's original allowed scope, including any section filter.
    A missing priority returns an empty priority arm, never an unrestricted fallback.
    """
    if not (1 <= limit <= PRIORITY_DEPTH) or not query.strip():
        raise ValueError("Invalid re-search limit or query")
    allowed = None if sections is None else frozenset(sections)
    if priority is not None and (not priority or (allowed is not None and priority not in allowed)):
        raise ValueError("Requested section is outside the original scope")
    start = perf_counter()
    query = query.strip()
    seen = set(seen)
    words = lexical_terms(SimpleNamespace(keywords=keywords or [query]), original)
    stats = dict(full={}, priority={}, limit=limit, priority_section=priority)
    full, focused = {}, {}
    if active and allowed != frozenset():
        full = _recall(index, active, allowed, query, words, seen, FULL_DEPTH, stats["full"])
        if priority is not None:
            focused = _recall(index, active, {priority}, query, words, seen, PRIORITY_DEPTH,
                              stats["priority"])

    # Use one reranker invocation and one vector read for the union. Keep the
    # original RRF signals per arm, since section filtering changes BM25 ranks.
    unique = {**focused, **full}
    scores = _scoring(index, query, unique, stats)
    mmr_start = perf_counter()
    positions = {key:i for i,key in enumerate(unique)}
    similarities = None
    if len(unique) > 1:
        try:
            similarities = _cosines(index.collection, list(unique.values()))
        except Exception:
            logger.warning("MMR vectors unavailable, preserving relevance order", exc_info=True)

    def ranked(items):
        hits = [dict(hit) for hit in items.values()]
        if scores:
            for hit in hits:
                hit["rerank_score"] = scores[hit["child_id"]]
            hits.sort(key=lambda h: -h["rerank_score"])
        for i, hit in enumerate(hits, 1):
            hit["rerank_rank"] = i
        ids = [positions[h["child_id"]] for h in hits]
        sim = (similarities[np.ix_(ids, ids)] if similarities is not None
               else np.zeros((len(ids), len(ids))))
        return rank_mmr(hits, sim)

    full_ranked, priority_ranked = ranked(full), ranked(focused)
    ranks = {}
    for lane, candidates in (("full", full_ranked), ("priority", priority_ranked)):
        for hit in candidates:
            ranks.setdefault(hit["child_id"], {})[lane] = hit["rerank_rank"]
    # Fuse across scopes. When cross-encoder scores are available, they take
    # precedence over rank fusion (RRF resolves ties, and is the fallback).
    merged = {}
    for key, signals in ranks.items():
        fusion = sum(1/(RRF_K + rank) for rank in signals.values())
        merged[key] = dict(unique[key], scope_ranks=signals, fusion_score=fusion)
    merged = dict(sorted(merged.items(), key=lambda pair: -pair[1]["fusion_score"]))
    combined = ranked(merged)
    _reserve_leaders(combined, full_ranked, priority_ranked, limit)
    stats.update(unique=len(unique), shared=len(full)+len(focused)-len(unique),
                 mmr=similarities is not None, mmr_ms=round((perf_counter()-mmr_start)*1000, 2),
                 elapsed_ms=round((perf_counter()-start)*1000, 2))
    return dict(full=full_ranked, priority=priority_ranked, combined=combined), stats
