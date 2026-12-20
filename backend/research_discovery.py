"""Read-only, local literature graph and explainable recommendation signals."""

import json
import hashlib
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from evidence_grounding import quote_span
from metadata_enrichment import DOI, normalize_doi
from search_text import normalized, terms


MAX_PAPERS = 100
REFERENCE = re.compile(
    r"(?im)^[ \t]*(?:[0-9IVX.]+[ \t]+)?(?:references|bibliography|参考文献|引用文献)[ \t:：]*$"
)
AFTER_REFERENCE = re.compile(r"(?im)^[ \t]*(?:appendix\b|supplementary material\b|附录|致谢)")
COMMON = frozenset("""
this that our these those using use used their based also than as at new can its all have has may
more not into first we results result approach work method methods analysis study paper propose proposed
research abstract introduction doi https http org www et al fig figure table show data pdf unknown
模型 方法 提出 基于 本文 研究 一种 使用 结果 通过 分析 摘要 实验 进行 以及 未知
""".split())


class DiscoveryRequest(BaseModel):
    mode: Literal["graph", "recommendations"] = "graph"
    document_ids: list[str] | None = Field(default=None, max_length=MAX_PAPERS)
    interests: str = Field(default="", max_length=320)


def _tokens(text):
    return [
        word for word in terms(re.sub(r"[-_/]", " ", text))
        if len(word) >= 2 and len(word) <= 40 and not word.isnumeric() and word not in COMMON
    ]


def _list(value):
    if isinstance(value, str):
        value = re.split("[，、,;；]", value)
    return [s.strip() for s in value or [] if isinstance(s, str) and s.strip()]


def _paper(doc_id, metadata):
    filename = metadata.get("filename") or ""
    title = metadata.get("title") or Path(filename).stem or "未命名文献"
    year = str(metadata.get("year") or "")
    # Upload also sets last_accessed_at. Only a later access counts as reading.
    accessed = metadata.get("last_accessed_at") or ""
    return {
        "id": doc_id, "title": title, "filename": filename,
        "year": int(year) if re.fullmatch(r"[1-2]\d{3}", year) else None,
        "doi": normalize_doi(metadata.get("doi")),
        "authors": _list(metadata.get("authors") or metadata.get("author"))[:60],
        "tags": _list(metadata.get("tags"))[:20],
        "favorite": bool(metadata.get("is_favorite")),
        "read": bool(accessed and accessed > (metadata.get("uploaded_at") or "")),
    }


def _weights(papers, abstracts):
    counts, frequency = {}, Counter()
    for p in papers:
        doc_id = p["id"]
        keywords = Counter(_tokens(p["title"]) + _tokens(" ".join(p["tags"])))
        words = Counter(_tokens(abstracts[doc_id][:1800]))
        scores = {t: min(3, n) for t, n in words.most_common(80)}
        for token in keywords:
            scores[token] = scores.get(token, 0) + 6
        counts[doc_id] = scores
        frequency.update(scores.keys())

    vectors = {}
    for p in papers:
        doc_id = p["id"]
        weighted = Counter({t: tf * (1 + math.log((1 + len(papers)) / (1 + frequency[t])))
                            for t, tf in counts[doc_id].items()})
        p["topics"] = [t for t, _ in weighted.most_common(6)]
        norm = math.hypot(*weighted.values()) or 1
        vectors[doc_id] = {t: w / norm for t, w in weighted.items()}
    return vectors


def _relations(papers, vectors):
    for a, b in combinations(papers, 2):
        left, right = a["id"], b["id"]
        if a["doi"] and a["doi"] == b["doi"]:
            continue
        names = {normalized(name) for name in a["authors"]} - COMMON
        shared = [name for name in b["authors"] if normalized(name) in names]
        if shared:
            yield {"from": left, "to": right, "kind": "author", "details": shared[:4]}
        x, y = vectors[left], vectors[right]
        overlap = Counter({t: w * y[t] for t, w in x.items() if t in y})
        similarity = sum(overlap.values())
        if similarity >= 0.12:
            yield {"from": left, "to": right, "kind": "topic",
                   "details": [t for t, _ in overlap.most_common(4)], "weight": round(similarity, 3)}


def _reference_source(paper, version, row, quote):
    chunk_id, content, raw = row
    meta = json.loads(raw)
    if meta.get("version_id") and meta["version_id"] != version:
        return None
    source = {
        "id": paper["id"], "document_version_id": version, "filename": paper["filename"],
        "chunk_id": chunk_id, "excerpt": content, "text_sha256": meta.get("text_sha256"),
    }
    if meta.get("version_id") == version and "page_index" in meta:
        source.update(version_id=version, page_index=meta["page_index"],
                      rects=json.loads(meta.get("rects_json") or "[]"),
                      source_map=json.loads(meta.get("source_map_json") or "[]"))
    pinpoint = quote_span(source, quote)
    if pinpoint:
        pinpoint.pop("source_map", None)
    return pinpoint


# Look for distinctive named benchmarks or methods in the indexed body, including
# mixed-case versions glued to adjoining PDF words. A mention is not a citation.
IDENTIFIER = re.compile(
    r"(?:[A-Z]{1,4}[a-z]{1,8}(?:[A-Z][a-z]{1,8})+|[A-Z]{3,12}(?:-[A-Z]{2,8})?)"
    r"[ \t]?\d{1,4}(?:\.\d{1,3})?(?![\d.]|\s*%)"
    r"|(?<![A-Za-z])(?:[A-Z]{1,4}[a-z]{1,8}(?:[A-Z][a-z]{1,8})+|[A-Z]{2,8}-[A-Z]{2,8})(?![A-Za-z\d])"
)


def _shared_terms(db, papers, versions):
    """Bound evidence retrieval to body passages and the active version of each document."""
    by_term, examples = defaultdict(dict), {}
    for paper in papers:
        key = paper["id"]
        version, generation = versions[key]
        seen = defaultdict(set)
        samples = {}
        for chunk, raw in db.execute(
                "SELECT id,content FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 180", (generation,)):
            parts = REFERENCE.split(raw, maxsplit=1)
            text = parts[0]
            for match in IDENTIFIER.finditer(text):
                name = match[0].replace(" ", "").replace("\t", "")
                if len(name) < 5 or name.startswith(("IEEE", "ACM", "ISBN", "ISSN")):
                    continue
                seen[name].add(chunk)
                start, end = max(0, match.start() - 45), match.end() + 65
                fragment = text[start:end].strip()
                context = bool(re.search(r"dataset|benchmark|samples|数据集|样本", fragment, re.I))
                if name not in samples or context and not samples[name][0]:
                    samples[name] = (context, chunk, fragment)
            if len(parts) > 1:
                break
        for name, chunks in seen.items():
            context, chunk, fragment = samples[name]
            if len(chunks) >= 2 or context and any(c.isdigit() for c in name):
                by_term[name][key] = (len(chunks), chunk, fragment)
    by_id = {p["id"]: p for p in papers}
    pairs = defaultdict(dict)
    for name, matches in by_term.items():
        if not 2 <= len(matches) <= max(8, len(papers) // 3):
            continue
        for a, b in combinations(matches, 2):
            if by_id[a]["doi"] and by_id[a]["doi"] == by_id[b]["doi"]:
                continue
            pairs[a, b][name] = min(matches[a][0], matches[b][0]) + 2 * ("." in name)
    for (a, b), weights in pairs.items():
        names = sorted(weights, key=weights.get, reverse=True)[:4]
        primary = names[0]
        for key in (a, b):
            if (key, primary) in examples:
                continue
            _, chunk, fragment = by_term[primary][key]
            version, generation = versions[key]
            row = db.execute("SELECT id,content,metadata FROM indexed_chunks WHERE generation=? AND id=?",
                             (generation, chunk)).fetchone()
            examples[key, primary] = _reference_source(by_id[key], version, row, fragment) if row else None
        proof = [examples[key, primary] for key in (a, b)]
        if all(proof):
            yield {"from": a, "to": b, "kind": "shared", "details": names, "examples": proof, "weight": 0.45}


def _references(db, papers, versions):
    # Conservative matching: a unique DOI or full substantial title inside an
    # explicit references section. Similarity and shared authors never imply citation.
    targets = defaultdict(list)
    for p in papers:
        if p["doi"]:
            targets[p["doi"]].append(p["id"])
        title = " ".join(re.findall(r"[^\W_]+", normalized(p["title"])))
        if len(title) >= 20 or len(re.findall(r"[\u3400-\u9fff]", title)) >= 10:
            targets[title].append(p["id"])
    unique = {key: ids[0] for key, ids in targets.items() if len(ids) == 1}
    titles = {key: target for key, target in unique.items() if not DOI.fullmatch(key)}
    if not unique:
        return
    for paper in papers:
        source = paper["id"]
        version, generation = versions[source]
        seen = {source}
        # Avoid reading the huge word-coordinate JSON until an actual match.
        rows = db.execute("""
            SELECT c.id,c.content,s.title FROM indexed_chunks c
            LEFT JOIN section_passages p ON p.chunk_id=c.id AND p.generation=c.generation
            LEFT JOIN document_sections s ON p.section_id=s.id AND s.generation=c.generation
            WHERE c.generation=? ORDER BY c.rowid DESC LIMIT 100
        """, (generation,)).fetchall()
        in_refs = False
        for chunk_id, content, section in reversed(rows):
            heading = REFERENCE.search(content)
            if heading or REFERENCE.fullmatch(section or ""):
                in_refs = True
            if not in_refs:
                continue
            text = content[heading.end():] if heading else content
            end = AFTER_REFERENCE.search(text)
            if end:
                in_refs = False
                text = text[:end.start()]
            matches = [(unique.get(normalize_doi(m[0])), "DOI", m[0]) for m in DOI.finditer(text)]
            words = list(re.finditer(r"[^\W_]+", text))
            canonical = " ".join(normalized(m[0]) for m in words)
            for title, target in titles.items():
                if target in seen:
                    continue
                pos = (" " + canonical + " ").find(" " + title + " ")
                if pos >= 0:
                    first = canonical[:pos].count(" ")
                    last = first + title.count(" ")
                    matches.append((target, "完整题名", text[words[first].start():words[last].end()]))
            for target, method, quote in matches:
                if not target or target in seen:
                    continue
                row = db.execute("SELECT id,content,metadata FROM indexed_chunks WHERE id=?", (chunk_id,)).fetchone()
                proof = _reference_source(paper, version, row, quote)
                if proof:
                    seen.add(target)
                    yield {"from": source, "to": target, "kind": "citation",
                           "details": [method], "proof": proof}


def _recommend(papers, vectors, edges, interests):
    by_id = {p["id"]: p for p in papers}
    seen = [p["id"] for p in papers if p["read"]][:8]
    favorites = [p["id"] for p in papers if p["favorite"]][:12]
    seeds = {key: 1 / (1 + i / 4) for i, key in enumerate(seen)}
    seeds.update({key: 1.2 for key in favorites})
    profile = Counter()
    for key, weight in seeds.items():
        for word, value in vectors[key].items():
            profile[word] += value * weight
    interest_terms = set(_tokens(interests))
    scores, reasons = Counter(), defaultdict(list)
    for key, vector in vectors.items():
        matches = sorted(interest_terms & vector.keys(), key=vector.get, reverse=True)
        if matches:
            scores[key] += 2 + sum(vector[t] for t in matches)
            reasons[key].append("研究兴趣匹配 · " + "、".join(matches[:4]))
    for link in edges:
        for origin, target in [(link["from"], link["to"]), (link["to"], link["from"])]:
            if origin not in seeds:
                continue
            kind = link["kind"]
            weight = 0.75 if kind == "citation" else 0.35 if kind == "author" else link["weight"]
            scores[target] += weight * seeds[origin] / math.sqrt(len(seeds))
            if len(reasons[target]) >= 3:
                continue
            relation = {"citation": "被其引用" if origin == link["from"] else "引用了它",
                        "author": "同名作者", "topic": "共同主题", "shared": "共同术语"}[kind]
            label = "收藏" if origin in favorites else "最近阅读"
            reasons[target].append(
                f"{label}《{by_id[origin]['title'][:60]}》 · {relation} · " + "、".join(link["details"][:3]))
    for p in papers:
        if p["id"] in scores and (p["read"] or p["favorite"]):
            scores[p["id"]] *= 0.5
    ranked = [{"id": k, "reasons": reasons[k]} for k, _ in scores.most_common(12)]
    return {"recommendations": ranked, "profile": [word for word, _ in profile.most_common(6)],
            "recent": len(seen), "favorites": len(favorites)}


def discover(catalog, request, collection=None):
    selected = None if request.document_ids is None else set(request.document_ids)
    with catalog.connect() as db:
        db.execute("BEGIN")
        docs = [
            (doc_id, json.loads(raw)["metadata"], version, generation)
            for doc_id, raw, version, generation in db.execute("""
                SELECT r.id,r.metadata,a.version_id,a.generation FROM catalog_records r
                JOIN active_indexes a ON a.doc_id=r.id WHERE r.kind='documents'
            """) if selected is None or doc_id in selected
        ]
        docs.sort(key=lambda d: d[1].get("last_accessed_at") or d[1].get("uploaded_at") or "", reverse=True)
        # Favor explicit signals when the library is larger than the request budget.
        subset = sorted(docs, key=lambda d: not d[1].get("is_favorite"))[:MAX_PAPERS]
        retained = {d[0] for d in subset}
        papers, abstracts, versions = [], {}, {}
        for doc_id, meta, version, generation in docs:
            if doc_id not in retained:
                continue
            papers.append(_paper(doc_id, meta))
            versions[doc_id] = (version, generation)
            abstracts[doc_id] = meta.get("abstract") or " ".join(c[0] for c in db.execute(
                "SELECT content FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 3", (generation,)
            ))
            abstracts[doc_id] = REFERENCE.split(abstracts[doc_id], maxsplit=1)[0]
        citations = list(_references(db, papers, versions))
        shared = list(_shared_terms(db, papers, versions))
        if request.mode == "graph":
            from graph_entities import extract_entities
            from graph_insights import cached_insights, vector_samples
            for paper in papers:
                paper["version_id"] = versions[paper["id"]][0]
            entities, links = extract_entities(db, papers, versions)
            insights, relations = cached_insights(db, versions)
            samples = vector_samples(db, versions) if collection is not None else {}
    vectors = _weights(papers, abstracts)
    edges = citations + shared + list(_relations(papers, vectors))
    report = {"papers": papers, "available": len(docs)}
    if request.mode == "recommendations":
        report.update(_recommend(papers, vectors, edges, request.interests))
    else:
        from graph_insights import semantic_relations
        edges.extend(relations)
        edges.extend(semantic_relations(collection, samples, papers))
        for edge in edges:
            pair = [edge["from"], edge["to"]]
            if edge["kind"] in {"shared", "author", "topic", "semantic"}:
                pair.sort()
            identity = json.dumps([edge["kind"], *pair])
            edge["id"] = "pair:" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        report.update(edges=edges, entities=entities, links=links, insights=insights)
    return report


def create_discovery_router(catalog, collection=None):
    router = APIRouter(prefix="/api/research")

    @router.post("/discovery")
    def discovery(request: DiscoveryRequest):
        return discover(catalog, request, collection)

    return router
