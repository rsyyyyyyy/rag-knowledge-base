"""Anonymous metadata lookups when OpenAlex search is unavailable."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from html import unescape
import json
import re
from threading import Lock
from time import monotonic, sleep
from urllib.parse import quote
from xml.etree import ElementTree

import httpx

from metadata_enrichment import CROSSREF, DOI


class FallbackUnavailable(Exception):
    """No usable response. Never include private query terms or response bodies."""


ARXIV = "https://export.arxiv.org/api/query"
ARXIV_ID = re.compile(r"(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z][a-zA-Z.-]{0,30}/[0-9]{7})(?:v[1-9][0-9]{0,3})?")
_ATOM = "{http://www.w3.org/2005/Atom}"
_MAX_BYTES = 2 * 1024 * 1024
_cache = OrderedDict()
_lock = Lock()
_arxiv_lock = Lock()
_crossref_lock = Lock()
_last_arxiv = -3.0
_next_request = {}


def _request(url, params):
    # Never follow redirects or accept a destination from a search result.
    provider = ARXIV if url == ARXIV else CROSSREF
    with _lock:
        if monotonic() < _next_request.get(provider, 0):
            raise FallbackUnavailable()
    with httpx.stream("GET", url, params=params, timeout=6, follow_redirects=False,
                      headers={"User-Agent": "NexusMind/1.0 (bibliographic search)"}) as response:
        if response.status_code == 404 and url.startswith(CROSSREF + "/"):
            return None
        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "")
            seconds = int(retry) if re.fullmatch(r"[0-9]{1,6}", retry) else 60
            with _lock:
                _next_request[provider] = monotonic() + min(86400, max(3, seconds))
        if not response.is_success:
            raise FallbackUnavailable()
        body = bytearray()
        for block in response.iter_bytes(chunk_size=65536):
            if len(body) + len(block) > _MAX_BYTES:
                raise FallbackUnavailable()
            body.extend(block)
        return body.decode("utf-8-sig")


def _text(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _arxiv(query, identifier):
    global _last_arxiv
    term = _text(query.replace('"', " "))
    params = {"id_list": identifier} if identifier else {
        "search_query": f'all:"{term}"', "max_results": 10, "sortBy": "relevance", "sortOrder": "descending",
    }
    # arXiv permits a single active API request and at most one every three seconds.
    if not _arxiv_lock.acquire(timeout=3):
        raise FallbackUnavailable()
    try:
        sleep(max(0, _last_arxiv + 3 - monotonic()))
        _last_arxiv = monotonic()
        body = _request(ARXIV, params)
    finally:
        _arxiv_lock.release()
    if "<!DOCTYPE" in body or "<!ENTITY" in body:
        raise FallbackUnavailable()
    feed = ElementTree.fromstring(body)
    if feed.tag != _ATOM + "feed":
        raise FallbackUnavailable()
    entries = feed.findall(_ATOM + "entry")
    papers = {}
    for entry in entries[:10]:
        link = _text(entry.findtext(_ATOM + "id"))
        code = re.sub(r"^https?://arxiv\.org/abs/", "", link)
        title = _text(entry.findtext(_ATOM + "title"))
        if not ARXIV_ID.fullmatch(code) or not title:
            continue
        base = re.sub(r"v\d+$", "", code)
        if identifier and identifier.lower() not in {code.lower(), base.lower()}:
            continue
        year = _text(entry.findtext(_ATOM + "published"))[:4]
        # Use the preprint DOI so that the PDF and version match this record.
        papers[code] = {
            "id": "ARXIV_" + code.replace("/", "_"), "provider": "arXiv", "title": title,
            "authors": [name for a in entry.findall(_ATOM + "author")[:6]
                        if (name := _text(a.findtext(_ATOM + "name")))],
            "year": int(year) if re.fullmatch(r"[0-9]{4}", year) else None,
            "doi": "https://doi.org/10.48550/arXiv." + base,
            "source_url": "https://arxiv.org/abs/" + code, "pdf_url": "https://arxiv.org/pdf/" + code,
            "can_download": True, "abstract": _text(entry.findtext(_ATOM + "summary"))[:12000],
        }
    if entries and not papers:
        raise FallbackUnavailable()
    return list(papers.values())


def _plain(value):
    return _text(unescape(re.sub(r"<[^>]{1,512}>", " ", _text(value))))


def _doi(value):
    ref = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", _text(value).lower())
    # A trailing parenthesis can be part of an actual DOI. Avoid guessing
    # punctuation here, since the identifier must match the exact response.
    if DOI.fullmatch(ref) and len(ref) <= 500 and not any(p in {"", ".", ".."} for p in ref.split("/")):
        return ref
    return ""


def _crossref(query, doi):
    if not _crossref_lock.acquire(timeout=3):
        raise FallbackUnavailable()
    try:
        if doi:
            body = _request(CROSSREF + "/" + quote(doi, safe="/"), None)
            if body is None:
                return []
        else:
            body = _request(CROSSREF, {"query.bibliographic": query, "rows": 10,
                                       "select": "DOI,title,author,issued,abstract"})
    finally:
        _crossref_lock.release()
    data = json.loads(body)
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict):
        raise FallbackUnavailable()
    rows = [message] if doi else message.get("items")
    if not isinstance(rows, list):
        raise FallbackUnavailable()
    papers = {}
    for row in rows[:10]:
        if not isinstance(row, dict):
            continue
        ref = _doi(row.get("DOI"))
        titles = row.get("title")
        if not ref or (doi and ref != doi) or not isinstance(titles, list) or not titles:
            continue
        title = _plain(titles[0])
        if not title:
            continue
        names = row.get("author")
        authors = []
        for a in names[:6] if isinstance(names, list) else []:
            if isinstance(a, dict):
                name = _text(a.get("name")) or " ".join(_text(a.get(k)) for k in ("given", "family")).strip()
                if name:
                    authors.append(name)
        try:
            year = row["issued"]["date-parts"][0][0]
        except (TypeError, IndexError, KeyError):
            year = None
        url = "https://doi.org/" + ref
        # A Crossref text-mining link alone is not proof of open access.
        papers[ref] = {
            "id": "CROSSREF_" + quote(ref, safe=""), "provider": "Crossref", "title": title, "authors": authors,
            "year": year if type(year) is int else None, "doi": url, "source_url": url,
            "pdf_url": None, "can_download": False, "abstract": _plain(row.get("abstract"))[:12000],
        }
    if rows and not papers:
        raise FallbackUnavailable()
    return list(papers.values())


def _attempt(lookup, query, identifier=""):
    try:
        return lookup(query, identifier)
    except (httpx.HTTPError, FallbackUnavailable, ValueError, RecursionError, ElementTree.ParseError):
        return None


def _title_key(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def _surname(paper):
    authors = paper["authors"]
    return _title_key(authors[0].split()[-1]) if authors else ""


def _title_search(query):
    # Both versions matter. A publisher DOI is useful for citations while
    # the corresponding preprint may be the only readable full text.
    with ThreadPoolExecutor(max_workers=1) as pool:
        arxiv = pool.submit(_attempt, _arxiv, query)
        published = _attempt(_crossref, query)
        preprints = arxiv.result()
    if preprints is None and published is None:
        raise FallbackUnavailable()
    rows = []
    for i in range(10):
        for source in (preprints, published):
            if source and i < len(source):
                rows.append(source[i])
    title = _title_key(query)
    # An exact title can still refer to another author's work. Keep all the
    # records separate and prefer a matching published version when possible.
    exact_preprints = [p for p in preprints or [] if _title_key(p["title"]) == title]
    surnames = {_surname(p) for p in exact_preprints} - {""}

    def rank(paper):
        if not title or _title_key(paper["title"]) != title:
            return 3
        if paper["provider"] == "arXiv":
            return 1
        return 0 if not exact_preprints or _surname(paper) in surnames else 2

    return sorted(rows, key=rank)[:10], preprints is None or published is None


def fallback_papers(query: str, doi: str = "") -> list[dict]:
    """Return up to ten papers. Only an exact DOI is eligible for a DOI lookup."""
    query = _text(query)
    if not 2 <= len(query) <= 500 or not query.isprintable():
        raise FallbackUnavailable()
    if doi:
        doi = _doi(doi)
        if not doi:
            raise FallbackUnavailable()
    key = doi, query.casefold()
    with _lock:
        expiry, cached = _cache.get(key, (0, None))
        if expiry > monotonic():
            return deepcopy(cached)
    code = doi.removeprefix("10.48550/arxiv.")
    partial = False
    if doi and code != doi and ARXIV_ID.fullmatch(code):
        rows = _attempt(_arxiv, query, code)
    elif doi:
        rows = _attempt(_crossref, query, doi)
    else:
        rows, partial = _title_search(query)
    if rows is None:
        raise FallbackUnavailable()
    if rows:
        with _lock:
            _cache[key] = monotonic() + (60 if partial else 3600), deepcopy(rows)
            while len(_cache) > 64:
                _cache.popitem(last=False)
    return rows
