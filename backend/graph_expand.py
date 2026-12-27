"""Read-only, on-demand OpenAlex expansion of a local or external seed set."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from hashlib import sha256
from itertools import zip_longest
import json
import re
from time import monotonic
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, Field, model_validator

from graph_openalex import OpenAlex, OpenAlexError
from graph_ranking import compact, directions, identity, public_paper, rank, work_id
from graph_seeds import load_seeds
from metadata_enrichment import normalize_doi
from research_discovery import _tokens

WorkID = Annotated[str, Field(pattern=r"^W\d{1,24}$")]
DocID = Annotated[str, Field(min_length=1, max_length=160)]


class LookupRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=500)


def lookup_paper(request: LookupRequest, client=None):
    """Read a single public record for the user's review without a title search."""
    text = request.identifier.strip()
    wid = re.fullmatch(r"(?:https?://(?:www\.)?openalex\.org/)?(W\d{1,24})/?", text, re.I)
    identifier = wid[1].upper() if wid else normalize_doi(text)
    if not identifier or re.search(r"[?#|]|\s", identifier):
        raise HTTPException(422, "请填写完整 DOI 或 OpenAlex 作品编号（W 开头）。")
    try:
        item = (client or OpenAlex()).work(identifier)
    except OpenAlexError as error:
        raise HTTPException(503, str(error)) from error
    if not item or not item.get("title"):
        raise HTTPException(404, "未找到对应的公开题录，请核对编号。")
    return public_paper(item)


class ExpandRequest(BaseModel):
    document_ids: list[DocID] = Field(default_factory=list, max_length=6)
    external_id: WorkID | None = None
    confirmed: dict[DocID, WorkID] = Field(default_factory=dict, max_length=6)
    query: str = Field(default="", max_length=140)
    plan_token: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    limit: int = Field(default=24, ge=1, le=36)

    @model_validator(mode="after")
    def valid_seeds(self):
        if bool(self.external_id) == bool(self.document_ids):
            raise ValueError("请选择 1–6 篇库内种子或一篇外部论文。")
        if len(set(self.document_ids)) != len(self.document_ids) or not set(self.confirmed) <= set(self.document_ids):
            raise ValueError("重复或无效的种子论文。")
        return self


def _subjects(seeds, groups, query):
    jobs = defaultdict(set)
    for group in groups:
        text = query.strip() or group["query"]
        if len(text) > 1:
            jobs[text].update(group["ids"])
    # Cover separate fields fairly. Prioritise specific repeated benchmarks
    # over ubiquitous models, never search raw paragraphs or excerpts.
    labels = defaultdict(set)
    for seed in seeds:
        for fact in seed["facts"]:
            if fact["role"] == "uses" and fact["kind"] == "dataset" or fact["role"] == "compares":
                name = fact["label"]
                if 4 <= len(name) <= 60:
                    labels[name].add(seed["id"])
    if not query.strip():
        for name in sorted(labels, key=lambda n: (-len(labels[n]), -len(n), n))[:3]:
            jobs[name].update(labels[name])
    return jobs


def _reference_queries(seeds):
    # Use a bounded sample of actual identifiers, including numbered
    # comparison methods. Do not transmit bibliography text to the provider.
    per_seed = []
    common = Counter(t for p in seeds for t in {compact(r["title"]) for r in p["references"]} if len(t) >= 16)
    repeated = {}
    for seed in seeds:
        numbers = {n for f in seed["facts"] if f["role"] == "compares"
                   for n in f.get("reference_numbers", [])}
        refs = sorted(seed["references"], key=lambda r: (r.get("number") not in numbers, -common[compact(r["title"])]))
        identifiers = []
        for ref in refs:
            doi = normalize_doi(ref["doi"]) or ("10.48550/arxiv." + ref["arxiv"] if ref.get("arxiv") else "")
            if not doi:
                continue
            count = common[compact(ref["title"])]
            if count > 1:
                repeated[doi] = count
            identifiers.append(doi)
        per_seed.append(identifiers)
    top = sorted(repeated, key=repeated.get, reverse=True)[:4]
    ordered = top + [d for row in zip_longest(*per_seed) for d in row if d]
    return list(dict.fromkeys(ordered))[:8]


def _local(catalog, request):
    seeds, library = load_seeds(catalog, request.document_ids)
    if len(seeds) != len(request.document_ids):
        raise HTTPException(409, "所选论文不存在或索引正在更新，请刷新图谱后再选。")
    return seeds, library


def _plan(seeds, query):
    groups = directions(seeds)
    plan = {
        "seeds": [{k: seed.get(k) for k in ("id", "title", "doi", "year", "filename")} for seed in seeds],
        "groups": groups,
        "queries": list(_subjects(seeds, groups, query)),
        "reference_dois": _reference_queries(seeds),
    }
    versions = [s.get("version_id") for s in seeds]
    plan["token"] = sha256(json.dumps([plan, versions], sort_keys=True).encode()).hexdigest()
    return plan


def preview(catalog, request):
    if request.external_id:
        raise HTTPException(422, "外部论文直接使用公开的 OpenAlex 编号。")
    return _plan(_local(catalog, request)[0], request.query)


def _external(work):
    paper = public_paper(work)
    paper.update(keywords=list(dict.fromkeys(_tokens(paper["title"])))[:5], references=[], facts=[], filename="")
    return paper


def _best_title(seed, works):
    choices = [w for w in works if identity(seed, public_paper(w))]
    if len(choices) == 1:
        return choices[0]
    return None


def _batch_ids(resolved):
    # Shared citations first, then interleave each seed's individual references.
    refs = [list(dict.fromkeys(work_id(v) for v in w.get("referenced_works") or [])) for w in resolved.values()]
    frequency = Counter(k for row in refs for k in row if k)
    common = [k for k, n in frequency.most_common(24) if n >= 2]
    related = [list(map(work_id, (w.get("related_works") or [])[:5])) for w in resolved.values()]
    pool = common + [k for row in zip_longest(*related) for k in row if k]
    pool.extend(k for row in zip_longest(*refs) for k in row if k)
    return list(dict.fromkeys(pool))[:50]


def _by_direction(candidates, groups):
    """Allocate slots across fields before truncation, preserving rank within each."""
    front, seen, queues, citing = [], set(), [], []
    def include(item):
        if item and item["id"] not in seen:
            front.append(item)
            seen.add(item["id"])

    for group in groups:
        ids = set(group["ids"])
        strong, clues = deque(), deque()
        followup = None
        for item in candidates:
            kinds = {r["kind"] for r in item["relations"] if r["seed_id"] in ids}
            if "cited" in kinds and not followup:
                followup = item
            if kinds:
                (strong if kinds - {"topic"} else clues).append(item)
        if strong or clues:
            include((strong or clues)[0])
            queues.append((len(ids), strong, clues))
            citing.append(followup)
    for item in citing:
        include(item)
    # Give a three-seed field three slots for each one from a single-seed
    # field. A short queue never blocks another, nor do clues displace evidence.
    for level in (1, 2):
        while any(q[level] for q in queues):
            for queue in queues:
                items = queue[level]
                for _ in range(queue[0]):
                    while items and items[0]["id"] in seen:
                        items.popleft()
                    if items:
                        include(items.popleft())
    return front + [c for c in candidates if c["id"] not in seen]


def expand(catalog, request, client=None):
    api = client or OpenAlex()
    seeds, library = _local(catalog, request)
    warnings, resolved, choices, works = {}, {}, {}, {}
    hits = defaultdict(set)
    deadline = monotonic() + 36
    if request.external_id:
        try:
            work = api.work(request.external_id)
        except OpenAlexError as error:
            raise HTTPException(503, str(error)) from error
        if not work:
            raise HTTPException(404, "OpenAlex 未找到该文献。")
        seed = _external(work)
        seeds = [seed]
        resolved[seed["id"]] = work

    plan = _plan(seeds, request.query)
    if request.plan_token and plan["token"] != request.plan_token:
        raise HTTPException(409, "论文版本或检索范围已改变，请重新点击「联网发现」确认。")
    subjects = _subjects(seeds, plan["groups"], request.query)
    pool = ThreadPoolExecutor(max_workers=4)
    def fetch(jobs):
        futures = [(key, label, pool.submit(method, arg)) for key, label, method, arg in jobs]
        wait([f for _, _, f in futures], timeout=max(0, deadline - monotonic()))
        for key, label, future in futures:
            if not future.done():
                future.cancel()
                warnings[label] = "等待超时，已保留其他来源的结果。"
                continue
            try:
                yield key, future.result()
            except OpenAlexError as error:
                warnings[label] = str(error)

    try:
        lookups = []
        for seed in seeds:
            sid = seed["id"]
            identifier = request.confirmed.get(sid) or seed.get("doi")
            if sid not in resolved and identifier:
                lookups.append((sid, "种子匹配", api.work, identifier))
        for sid, item in fetch(lookups):
            if item:
                resolved[sid] = item
        missing = {seed["id"]: seed for seed in seeds if seed["id"] not in resolved}
        jobs = [(sid, "题名匹配", api.title, seed["title"][:460]) for sid, seed in missing.items()]
        if len(plan["reference_dois"]) > 1:
            jobs.append((None, "参考条目批量查询", api.references, plan["reference_dois"]))
        for key, items in fetch(jobs):
            if key is None:
                works.update({work_id(w["id"]): w for w in items})
            else:
                match = _best_title(missing[key], items)
                if match:
                    resolved[key] = match
                elif items:
                    choices[key] = [public_paper(w) for w in items[:4]]
        # Prioritise verifiable references and citations before keyword searches.
        matched = {normalize_doi(w.get("doi")) for w in works.values()}
        jobs = []
        ids = [k for k in _batch_ids(resolved) if k not in works]
        if ids:
            jobs.append((("batch", None), "参考文献", api.batch, ids))
        jobs += [(("citing", sid), "被引论文", api.citing, work_id(w["id"])) for sid, w in resolved.items()]
        jobs += [(("term", term), "主题检索", api.search, term) for term in subjects]
        jobs += [(("ref", doi), "参考条目", api.work, doi) for doi in plan["reference_dois"] if doi not in matched]
        for (branch, value), items in fetch(jobs):
            for item in ([items] if branch == "ref" and items else items or []):
                wid = work_id(item["id"])
                refs = set(item.get("referenced_works") or [])
                refs.update(works.get(wid, {}).get("referenced_works") or [])
                if branch == "term":
                    for sid in subjects[value]:
                        hits[sid].add(wid)
                if branch == "citing":
                    # The filter itself establishes the inverse citation, even
                    # when the returned work's reference list is truncated.
                    refs.add(resolved[value]["id"])
                works[wid] = {**item, "referenced_works": sorted(refs)}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    for entry in plan["seeds"]:
        sid = entry["id"]
        match = resolved.get(sid)
        entry["work_id"] = work_id(match["id"]) if match else None
        entry["choices"] = choices.get(sid, [])
    candidates = rank(seeds, library, works, resolved, hits)
    candidates = _by_direction(candidates, plan["groups"])
    return {**plan, "warnings": [key + " · " + value for key, value in warnings.items()],
            "candidates": candidates[:request.limit], "total": len(candidates)}
