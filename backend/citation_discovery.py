"""Fetch one direction of an explicitly selected paper's citation list. No PDFs or LLMs."""
import json
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from graph_openalex import OpenAlex, OpenAlexError
from graph_ranking import compact, identity, public_paper, work_id
from graph_seeds import _PRIVATE
from metadata_enrichment import normalize_doi
from research_discovery import _paper


class CitationRequest(BaseModel):
    seed_id: str = Field(min_length=1, max_length=160)
    direction: Literal["references", "citations"]
    online: bool = False
    page: int = Field(default=1, ge=1, le=100)
    # Pin subsequent pages to the same public work even if search rankings change.
    expected_id: str | None = Field(default=None, pattern=r"^W[0-9]{1,24}$")
    version_id: str | None = Field(default=None, max_length=160)


def _seed(catalog, request):
    with catalog.connect() as db:
        row = db.execute("""
            SELECT r.metadata,a.version_id FROM catalog_records r
            JOIN active_indexes a ON a.doc_id=r.id
            WHERE r.kind='documents' AND r.id=?""", (request.seed_id,)).fetchone()
    if not row or request.version_id and row[1] != request.version_id:
        raise HTTPException(409, "起点论文已更新、移除或尚未完成索引，请刷新推荐。")
    meta = json.loads(row[0])["metadata"]
    paper = _paper(request.seed_id, meta)
    # Never use _paper's fallback filename, author details, interest, or document snippets as queries.
    title = " ".join((meta.get("title") or "").split())
    paper["title"] = title if 2 <= len(title) <= 500 and not _PRIVATE.search(title) else ""
    return paper


def _same_title(seed, other):
    return (bool(seed["title"]) and compact(seed["title"]) == compact(other.get("title"))
            and identity(seed, other))


def _resolve(seed, client):
    if seed["doi"]:
        work = client.work(seed["doi"])
        if work and normalize_doi(work.get("doi")) == seed["doi"]:
            return work
    if not seed["title"]:
        raise HTTPException(422, "缺少可核对的公开题名或 DOI，请在知识库补充论文信息。")
    problem = None
    try:
        works = client.title(seed["title"])
    except OpenAlexError as error:
        works, problem = [], error
    matches = [w for w in works if _same_title(seed, public_paper(w))]
    published = [w for w in matches if not normalize_doi(w.get("doi")).startswith("10.48550/arxiv.")]
    if len(published) == 1:
        return published[0]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise HTTPException(409, "匹配到多条同名论文，请在知识库补充 DOI 后重试。")

    # Anonymous title searches may be throttled while DOI lookups remain available.
    from paper_search_fallback import fallback_papers, FallbackUnavailable
    try:
        others = fallback_papers(seed["title"])
    except FallbackUnavailable:
        others = []
    dois = {doi for item in others if _same_title(seed, item) and (doi := normalize_doi(item.get("doi")))}
    published_dois = {d for d in dois if not d.startswith("10.48550/arxiv.")}
    if len(published_dois) <= 1:
        for group in (published_dois, dois - published_dois):
            if len(group) == 1:
                work = client.work(next(iter(group)))
                if work and _same_title(seed, public_paper(work)):
                    return work
    if problem:
        raise problem
    raise HTTPException(409, "未能唯一核对起点论文。请确认知识库中的完整题名、DOI 和作者，或稍后再试。")


def _entry(row):
    return {"work_id": work_id(row["id"]), "title": " ".join((row.get("title") or "").split()),
            "doi": normalize_doi(row.get("doi")), "year": row.get("publication_year")}


def citation_list(catalog, request, client=None):
    seed = _seed(catalog, request)
    if not request.online:
        from local_references import local_references
        rows = local_references(catalog, seed["id"]) if request.direction == "references" else []
        return {"items": rows, "total": len(rows), "next_page": None}
    client = client or OpenAlex()
    try:
        work = _resolve(seed, client)
        selected = _entry(work)
        if request.expected_id and request.expected_id != selected["work_id"]:
            raise HTTPException(409, "匹配到的公开版本已变化，请重新查询。")
        rows, total = client.citation_page(work, request.direction, request.page)
    except OpenAlexError as error:
        raise HTTPException(503, str(error)) from error
    items = [_entry(r) for r in rows if work_id(r["id"]) != selected["work_id"]]
    return {"items": items, "seed": selected, "total": total, "truncated": total > 10_000,
            "next_page": request.page + 1 if request.page * 100 < min(total, 10_000) else None}
