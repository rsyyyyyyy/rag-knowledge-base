from collections import OrderedDict
import re
from threading import Lock
from time import monotonic
from urllib.parse import quote, urljoin, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Query, Response

from paper_search_fallback import ARXIV_ID, FallbackUnavailable, fallback_papers


router = APIRouter(prefix="/api/online-papers")
OPENALEX = "https://api.openalex.org/works"
FIELDS = "id,title,doi,publication_year,authorships,primary_location,best_oa_location,locations,abstract_inverted_index"
PDF_HOSTS = {
    "arxiv.org", "export.arxiv.org", "aclanthology.org", "proceedings.mlr.press",
    "openaccess.thecvf.com", "pmc.ncbi.nlm.nih.gov", "europepmc.org", "acm.org",
    "dl.acm.org", "www.nature.com", "www.science.org", "www.frontiersin.org",
    "www.mdpi.com", "journals.plos.org", "link.springer.com",
}
DOI = re.compile(r"10\.\d{4,9}/\S+", re.IGNORECASE)
MAX_PDF_BYTES = 20 * 1024 * 1024
_pdf_links = OrderedDict()
_pdf_lock = Lock()


def _openalex(query, identifier=""):
    # The shared client imports FIELDS and DOI from this module. Reuse its
    # per-operation rate limits, response validation, and in-memory cache.
    from graph_openalex import OpenAlex, OpenAlexError

    api = OpenAlex()
    try:
        if identifier:
            work = api.work(identifier)
            return [work] if work else []
        return api.search(query, limit=10)
    except OpenAlexError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def public_link(value):
    if not isinstance(value, str) or len(value) > 8192 or "\\" in value or not value.isprintable():
        return None
    try:
        url = urlsplit(value)
        return value if url.scheme == "https" and url.hostname and url.username is None else None
    except ValueError:
        return None


def trusted_pdf(value):
    if not public_link(value):
        return False
    try:
        url = urlsplit(value)
        return url.hostname in PDF_HOSTS and url.port in {None, 443}
    except ValueError:
        return False


def describe(work):
    locations = [work.get("best_oa_location"), work.get("primary_location"), *(work.get("locations") or [])]
    pdf_urls = list(dict.fromkeys(
        url for loc in locations if loc and loc.get("is_oa")
        if (url := public_link(loc.get("pdf_url")))
    ))
    doi = public_link(work.get("doi"))
    arxiv = re.fullmatch(r"https://doi\.org/10\.48550/arxiv\.([\w./-]+)", doi or "", re.IGNORECASE)
    if arxiv and ARXIV_ID.fullmatch(arxiv[1]):
        pdf_urls.insert(0, "https://arxiv.org/pdf/" + arxiv[1])
    abstract = work.get("abstract_inverted_index") or {}
    words = sorted((index, word) for word, indices in abstract.items() for index in indices)
    paper = {
        "id": work["id"].rsplit("/", 1)[-1],
        "title": work.get("title") or "未命名论文",
        "year": work.get("publication_year"),
        "authors": [entry["author"]["display_name"] for entry in (work.get("authorships") or [])[:6]
                    if entry.get("author", {}).get("display_name")],
        "doi": doi,
        "source_url": doi or next((link for loc in locations if loc
                                   if (link := public_link(loc.get("landing_page_url")))), work["id"]),
        "pdf_url": pdf_urls[0] if pdf_urls else None,
        "pdf_candidates": [url for url in pdf_urls if trusted_pdf(url)][:4],
        "abstract": " ".join(word for _, word in words),
    }
    # Keep only source-verified links, never PDF content. A search result can
    # still open if OpenAlex starts throttling lookup between search and read.
    if paper["pdf_candidates"]:
        with _pdf_lock:
            _pdf_links[paper["id"]] = monotonic() + 900, paper["title"][:120], tuple(paper["pdf_candidates"])
            _pdf_links.move_to_end(paper["id"])
            while len(_pdf_links) > 128:
                _pdf_links.popitem(last=False)
    return paper


@router.get("")
def search_papers(q: str = Query(min_length=2, max_length=500)):
    query = " ".join(q.split())
    if not 2 <= len(query) <= 500 or not query.isprintable():
        raise HTTPException(status_code=422, detail="请输入标题、DOI 或主题。")
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", query, flags=re.IGNORECASE)
    doi = doi.lower() if DOI.fullmatch(doi) else ""
    if doi and any(part in {"", ".", ".."} for part in doi.split("/")):
        raise HTTPException(status_code=422, detail="无效的 DOI。")
    failure = None
    try:
        works = _openalex(query, doi)
    except HTTPException as error:
        failure = error
        works = []
    if not works:
        try:
            return {"papers": fallback_papers(query, doi)}
        except FallbackUnavailable:
            if failure:
                raise HTTPException(status_code=503, detail=f"{failure.detail} 备用检索源也暂不可用。") from None
            return {"papers": []}
    papers = [describe(work) for work in works]
    for paper in papers:
        paper["provider"] = "OpenAlex"
        paper["can_download"] = bool(paper.pop("pdf_candidates"))
    return {"papers": papers}


def download_pdf(url):
    with httpx.Client(timeout=15, follow_redirects=False) as client:
        for _ in range(4):
            if not trusted_pdf(url):
                return None
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                if not response.is_success:
                    return None
                data = bytearray()
                for chunk in response.iter_bytes(chunk_size=65536):
                    data.extend(chunk)
                    if len(data) > MAX_PDF_BYTES:
                        return None
                    if len(data) >= 1024 and b"%PDF-" not in data[:1024]:
                        return None
                return bytes(data) if b"%PDF-" in data[:1024] else None
    return None


@router.get("/{work_id}/pdf")
def get_paper_pdf(work_id: str):
    code = work_id.removeprefix("ARXIV_").replace("_", "/")
    if work_id.startswith("ARXIV_") and ARXIV_ID.fullmatch(code):
        work = {"title": work_id, "pdf_candidates": ["https://arxiv.org/pdf/" + code]}
    elif re.fullmatch(r"W[0-9]{1,24}", work_id):
        with _pdf_lock:
            expires, title, links = _pdf_links.get(work_id, (0, "", ()))
        if expires > monotonic():
            work = {"title": title, "pdf_candidates": links}
        else:
            works = _openalex("", work_id)
            if not works:
                raise HTTPException(status_code=404, detail="OpenAlex 中没有找到这篇论文。")
            work = describe(works[0])
    else:
        raise HTTPException(status_code=422, detail="无效的论文编号。")
    for url in work["pdf_candidates"]:
        try:
            pdf = download_pdf(url)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            continue
        if pdf:
            filename = quote(work["title"][:120] + ".pdf", safe="")
            return Response(pdf, media_type="application/pdf", headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
                "X-Content-Type-Options": "nosniff",
            })
    raise HTTPException(status_code=404, detail="未能自动读取开放 PDF。可使用摘要，或从来源页面下载原件后手动上传。")
