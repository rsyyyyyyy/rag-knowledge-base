"""Anonymous, bounded OpenAlex access for one-hop paper discovery."""
from collections import OrderedDict
from concurrent.futures import Future
from functools import lru_cache
import json
import re
from threading import BoundedSemaphore, Lock
from time import monotonic
from urllib.parse import quote

import httpx

from online_papers import DOI, FIELDS, OPENALEX
from metadata_enrichment import normalize_doi


class OpenAlexError(Exception):
    """Safe to display even when the request contains a private draft title."""


_FIELDS = FIELDS + ",topics,referenced_works,cited_by_count,related_works"
_WORK = re.compile(r"(?:https?://(?:www\.)?openalex\.org/)?(W[0-9]{1,24})/?", re.I)
_MAX_BYTES = 8 * 1024 * 1024
_CACHE_BYTES = 24 * 1024 * 1024
_TTL = 24 * 3600

# Cache immutable responses so a caller annotating a result cannot modify a
# later user's result. Coalesce concurrent identical requests across instances.
_lock = Lock()
_slots = BoundedSemaphore(4)
_cache = OrderedDict()
_pending = {}
_cooldown = {}


def _work_id(value):
    match = _WORK.fullmatch(value.strip()) if isinstance(value, str) else None
    return match[1].upper() if match else None


def _query(value):
    text = " ".join(value.split()) if isinstance(value, str) else ""
    if len(text) < 2 or len(text) > 500 or not text.isprintable():
        raise OpenAlexError("请输入 2–500 个字符的论文标题或检索词。")
    return text


def _rate_error(seconds):
    return OpenAlexError(f"OpenAlex 匿名检索已限流，请约 {max(1, int(seconds))} 秒后重试。")


@lru_cache(maxsize=1)
def _client():
    return httpx.Client(timeout=8, limits=httpx.Limits(max_connections=4, keepalive_expiry=30))


def _fetch(path, params, bucket):
    if not _slots.acquire(timeout=6):
        raise OpenAlexError("OpenAlex 查询繁忙，请稍后重试。")
    try:
        with _lock:
            wait = _cooldown.get(bucket, 0) - monotonic()
        if wait > 0:
            raise _rate_error(wait)
        with _client().stream("GET", OPENALEX + path, params=params, follow_redirects=False) as response:
            if response.status_code == 404 and path:
                return b"null"
            if response.status_code == 429:
                try:
                    delay = min(86400, max(1, int(response.headers.get("Retry-After", "60"))))
                except ValueError:
                    delay = 60
                # Anonymous search can be throttled while ID lookup still works.
                with _lock:
                    _cooldown[bucket] = monotonic() + delay
                raise _rate_error(delay)
            if response.status_code in {401, 403}:
                raise OpenAlexError("OpenAlex 暂时不接受匿名访问，请稍后重试。")
            if not response.is_success:
                raise OpenAlexError(f"OpenAlex 请求失败（HTTP {response.status_code}）。")
            raw = bytearray()
            for block in response.iter_bytes(chunk_size=65536):
                if len(raw) + len(block) > _MAX_BYTES:
                    raise OpenAlexError("OpenAlex 返回数据过大，请缩小检索范围。")
                raw.extend(block)
            return bytes(raw)
    except httpx.TimeoutException as exc:
        raise OpenAlexError("OpenAlex 查询超时，请稍后重试。") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise OpenAlexError("暂时无法连接 OpenAlex，请检查网络后重试。") from exc
    finally:
        _slots.release()


def _decode(raw, single, with_count=False):
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise OpenAlexError("未能解析 OpenAlex 返回的论文信息。") from exc
    if single and data is None:
        return None
    items = [data] if single else data.get("results") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise OpenAlexError("OpenAlex 返回的论文列表格式异常。")
    results = []
    for item in items:
        if not isinstance(item, dict) or not (wid := _work_id(item.get("id"))):
            continue
        if not isinstance(item.get("title") or "", str):
            continue
        item["id"] = "https://openalex.org/" + wid
        if type(item.get("publication_year")) is not int:
            item["publication_year"] = None
        if not isinstance(item.get("doi"), str):
            item["doi"] = None
        for key in ("referenced_works", "related_works"):
            values = item.get(key)
            item[key] = [v for v in values if _work_id(v)] if isinstance(values, list) else []
        for key in ("topics", "locations", "authorships"):
            values = item.get(key)
            item[key] = [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []
        item["authorships"] = [a for a in item["authorships"] if isinstance(a.get("author"), dict)
                               and isinstance(a["author"].get("display_name"), str)]
        for key in ("primary_location", "best_oa_location"):
            if not isinstance(item.get(key), dict):
                item[key] = None
        for location in [item["primary_location"], item["best_oa_location"], *item["locations"]]:
            if not location:
                continue
            for key in ("landing_page_url", "pdf_url"):
                if not isinstance(location.get(key), str):
                    location[key] = None
            source = location.get("source")
            if not isinstance(source, dict) or not isinstance(source.get("display_name"), str):
                location["source"] = None
        abstract = item.get("abstract_inverted_index")
        if not isinstance(abstract, dict) or not all(
                isinstance(pos, list) and all(isinstance(i, int) for i in pos) for pos in abstract.values()):
            item["abstract_inverted_index"] = None
        results.append(item)
    if items and not results:
        raise OpenAlexError("OpenAlex 没有返回有效的作品编号。")
    if with_count:
        meta = data.get("meta")
        count = meta.get("count") if isinstance(meta, dict) else None
        if type(count) is not int or count < 0:
            raise OpenAlexError("OpenAlex 未返回有效的题录总数，请重试。")
        return results, count
    return results[0] if single else results


def _request(path="", *, limit=12, with_count=False, **params):
    if not path:
        if type(limit) is not int or not 1 <= limit <= (100 if with_count else 50):
            raise OpenAlexError("每次可查询 1–50 篇论文。")
        params["per_page"] = limit
    bucket = "search" if "search" in params or params.get("filter", "").startswith("title.search:") else "works"
    key = path, tuple(sorted(params.items()))
    with _lock:
        expires, cached = _cache.get(key, (0, None))
        if expires > monotonic():
            _cache.move_to_end(key)
        else:
            cached = None
            _cache.pop(key, None)
            leader = key not in _pending
            future = _pending.setdefault(key, Future())
    if cached is not None:
        return _decode(cached, bool(path), with_count)
    if not leader:
        try:
            return _decode(future.result(timeout=15), bool(path), with_count)
        except TimeoutError as exc:
            raise OpenAlexError("等待 OpenAlex 查询超时。") from exc
    try:
        raw = _fetch(path, {"select": _FIELDS, **params}, bucket)
        result = _decode(raw, bool(path), with_count)
        if result:
            with _lock:
                _cache[key] = monotonic() + _TTL, raw
                while len(_cache) > 192 or sum(len(entry[1]) for entry in _cache.values()) > _CACHE_BYTES:
                    _cache.popitem(last=False)
        future.set_result(raw)
        return result
    except Exception as error:
        future.set_exception(error)
        raise
    finally:
        with _lock:
            _pending.pop(key, None)


class OpenAlex:
    """Only send public identifiers and explicitly selected search terms."""

    def work(self, identifier: str) -> dict | None:
        if work_id := _work_id(identifier):
            return _request("/" + work_id)
        value = identifier.strip() if isinstance(identifier, str) else ""
        doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value, flags=re.I)
        if (not DOI.fullmatch(doi) or len(doi) > 500 or not doi.isprintable()
                or any(part in {".", ".."} for part in doi.split("/"))):
            raise OpenAlexError("无效的 OpenAlex 作品编号或 DOI。")
        return _request("/https://doi.org/" + quote(doi.lower(), safe="/"))

    def title(self, query: str, limit=6) -> list[dict]:
        # Commas and pipes can introduce unrelated OpenAlex filter clauses.
        value = _query(re.sub(r'[,|:"!+<>]', " ", _query(query)))
        return _request(filter="title.search:" + value, limit=limit)

    def search(self, query: str, limit=12) -> list[dict]:
        return _request(search=_query(query), limit=limit)

    def citing(self, work_id: str, limit=12) -> list[dict]:
        value = _work_id(work_id)
        if not value:
            raise OpenAlexError("无效的 OpenAlex 作品编号。")
        return _request(filter="cites:" + value, limit=limit)

    def citation_page(self, work, direction, page):
        """Use the bibliography IDs in source order, and the inverse index for incoming edges."""
        wid = _work_id(work.get("id"))
        if not wid or type(page) is not int or not 1 <= page <= 100:
            raise OpenAlexError("无效的作品编号或页码。")
        fields = "id,title,doi,publication_year"
        if direction == "citations":
            return _request(filter="cites:" + wid, sort="publication_date:desc", page=page,
                            select=fields, with_count=True, limit=100)
        if direction != "references":
            raise OpenAlexError("未知的引用方向。")
        ids = list(dict.fromkeys(key for v in work.get("referenced_works", [])
                                 if (key := _work_id(v)) and key != wid))
        wanted = ids[(page - 1) * 100:page * 100]
        if not wanted:
            return [], len(ids)
        rows, _ = _request(filter="openalex:" + "|".join(wanted), select=fields,
                           with_count=True, limit=len(wanted))
        by_id = {_work_id(row["id"]): row for row in rows}
        return [by_id[k] for k in wanted if k in by_id], len(ids)

    def references(self, dois: list[str]) -> list[dict]:
        # DOI strings containing filter delimiters must use individual lookups.
        wanted = sorted({d for d in dois if DOI.fullmatch(d) and len(d) <= 180 and
                         not re.search(r"[,|!<>+?#\s]", d)})
        if not wanted:
            return []
        if len(wanted) > 8:
            raise OpenAlexError("参考条目过多。")
        rows = _request(filter="doi:" + "|".join("https://doi.org/" + d for d in wanted), limit=25)
        return [r for r in rows if normalize_doi(r.get("doi")) in wanted]

    def batch(self, ids: list[str]) -> list[dict]:
        wanted = list(dict.fromkeys(_work_id(value) for value in ids))
        if not wanted:
            return []
        if None in wanted or len(wanted) > 50:
            raise OpenAlexError("一次最多查询 50 个有效的 OpenAlex 作品编号。")
        rows = _request(filter="openalex:" + "|".join(sorted(wanted)), limit=len(wanted))
        by_id = {_work_id(row["id"]): row for row in rows}
        return [by_id[key] for key in wanted if key in by_id]
