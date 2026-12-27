"""Local, evidence-backed bibliographic links between selected papers."""

import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import PureWindowsPath

from fastapi import HTTPException

from graph_seeds import _references
from metadata_enrichment import PLACEHOLDER_DOI, PLACEHOLDER_TITLES, normalize_doi
from research_discovery import _paper
from search_text import normalized


def _title(text):
    if not text or PLACEHOLDER_TITLES.match(text):
        return ""
    # Spaces and word breaks vary across PDF layouts. Preserve decimal versions
    # and meaningful symbols so that e.g. 2.0 cannot match 20 or C++ match C.
    key = re.sub(r"(?<!\d)\.|\.(?!\d)|[^\w.+#]|_", "", normalized(text))
    han = len(re.findall(r"[\u3400-\u9fff]", key))
    if han >= 8 or len(re.findall(r"[^\W\d_]", key)) >= 20:
        return key
    return ""


def _identifier(ref):
    doi = normalize_doi(ref.get("doi"))
    if doi and not PLACEHOLDER_DOI.search(doi):
        return doi
    if ref.get("arxiv"):
        return "10.48550/arxiv." + ref["arxiv"]
    return ""


def _record(ref):
    return {**ref, "key": _title(ref["title"]), "identifier": _identifier(ref)}


def _distinct(references, source):
    """One count per identifiable work. Do not merge different DOI versions."""
    output, seen = [], set()
    for raw in references:
        row = _record(raw)
        doi, title = row["identifier"], row["key"]
        if not (doi or title) or (doi and doi == source["identifier"]) or (title and title == source["key"]):
            continue
        identity = ("id", doi) if doi else ("title", title, row["year"])
        if identity not in seen:
            seen.add(identity)
            output.append(row)
    # Different chunks may repeat an entry with and without the identifier.
    identified = {(r["key"], r["year"]) for r in output if r["identifier"] and r["key"]}
    return [r for r in output if r["identifier"] or (r["key"], r["year"]) not in identified]


def _index(records):
    identifiers, titles = defaultdict(list), defaultdict(list)
    for r in records:
        if r["identifier"]:
            identifiers[r["identifier"]].append(r)
        if r["key"]:
            titles[r["key"]].append(r)
    return identifiers, titles


def _matches(left, right):
    """Exact identifiers first, then unambiguous titles across the two lists."""
    ids_a, titles_a = left
    ids_b, titles_b = right
    for key in sorted(ids_a.keys() & ids_b.keys()):
        if len(ids_a[key]) == len(ids_b[key]) == 1:
            yield ids_a[key][0], ids_b[key][0], "arXiv" if key.startswith("10.48550/arxiv.") else "DOI"
    for key in sorted(titles_a.keys() & titles_b.keys()):
        if len(titles_a[key]) != 1 or len(titles_b[key]) != 1:
            continue
        a, b = titles_a[key][0], titles_b[key][0]
        if (a["identifier"] and b["identifier"]) or a["identifier"] in ids_b or b["identifier"] in ids_a:
            continue  # IDs conflict or an ID match takes priority over a title alias.
        family = a.get("family")
        if family and b.get("family") and family != b["family"]:
            continue
        if family and b.get("authors"):
            byline = re.findall(r"[^\W\d_]+", b["authors"][0].casefold())
            if (len(byline) >= 2 and all(w.isascii() for w in byline)
                    and family.isascii() and family not in byline):
                continue
        if a["year"] and b["year"]:
            if a["year"] != b["year"]:
                continue
            method = "完整题名与年份"
        else:
            method = "完整题名"
        yield a, b, method


def _evidence(a, b, method):
    # Prefer the more legible rendering when a PDF lost inter-word spaces.
    title = max((a["title"], b["title"]), key=lambda s: s.count(" "))
    doi = a["identifier"] or b["identifier"]
    return {"title": title or doi, "doi": doi, "method": method, "proof": a["proof"]}


def _direct(papers, indexes):
    targets = _index(papers)
    for paper in papers:
        source = paper["id"]
        seen = {source}
        for entry, target, method in _matches(indexes[source], targets):
            dest = target["id"]
            if dest in seen:
                continue
            seen.add(dest)
            proof = _evidence(entry, target, method)
            yield {"source": source, "target": dest, "kind": "citation", "evidence": [proof]}


def direct_citations(db, papers, versions, directory, titled):
    """Discovery and bibliography use identical match rules, including ambiguity checks."""
    if len(papers) < 2:
        return
    selected, indexes = [], {}
    for raw in papers:
        doc = raw["id"]
        version, generation = versions[doc]
        paper = _record({**raw, "version_id": version})
        if doc not in titled:
            paper["key"] = ""
        selected.append(paper)
        indexes[doc] = _index(_distinct(_references(db, paper, generation, directory), paper))
    for link in _direct(selected, indexes):
        entry = link["evidence"][0]
        yield {"from": link["source"], "to": link["target"], "kind": "citation",
               "details": [entry["method"]], "proof": entry["proof"]}


def _links(papers, indexes):
    # The selected papers are the entire universe of citing witnesses.
    citations = defaultdict(dict)
    for edge in _direct(papers, indexes):
        citations[edge["source"]][edge["target"]] = edge["evidence"][0]["proof"]
        yield edge

    for a, b in combinations(papers, 2):
        if a["identifier"] and a["identifier"] == b["identifier"]:
            continue
        pair = {"source": a["id"], "target": b["id"]}
        common = [{**_evidence(x, y, method), "other_proof": y["proof"]}
                  for x, y, method in _matches(indexes[a["id"]], indexes[b["id"]])]
        if common:
            yield {**pair, "kind": "coupling", "evidence": common}
        witnesses = []
        for w in papers:
            cited = citations.get(w["id"], {})
            if a["id"] in cited and b["id"] in cited:
                witnesses.append({"title": w["title"], "doi": w["identifier"], "method": "同篇引用",
                                  "witness_id": w["id"], "proof": cited[a["id"]], "other_proof": cited[b["id"]]})
        if witnesses:
            yield {**pair, "kind": "cocited", "evidence": witnesses}


def bibliography(catalog, document_ids: list[str]):
    """Build an in-memory graph from one snapshot of the active local indexes."""
    if not 1 <= len(document_ids) <= 6 or len(set(document_ids)) != len(document_ids):
        raise HTTPException(422, "请选择 1–6 篇不同的论文。")
    papers, indexes, summary = [], {}, []
    with catalog.connect() as db:
        db.execute("BEGIN")
        for doc_id in document_ids:
            row = db.execute("""
                SELECT r.metadata,a.version_id,a.generation FROM catalog_records r
                JOIN active_indexes a ON a.doc_id=r.id WHERE r.kind='documents' AND r.id=?
            """, (doc_id,)).fetchone()
            if not row:
                raise HTTPException(409, "部分论文已移除或尚未完成索引，请刷新图谱。")
            raw, version, generation = row
            metadata = json.loads(raw)["metadata"]
            metadata["filename"] = PureWindowsPath(metadata.get("filename") or "").name
            paper = _record({**_paper(doc_id, metadata), "version_id": version})
            if not metadata.get("title"):
                paper["key"] = ""  # A renamed file is not a bibliographic identifier.
            papers.append(paper)
            entries = _distinct(_references(db, paper, generation, getattr(catalog, "directory", None)), paper)
            indexes[doc_id] = _index(entries)
            summary.append({"id": doc_id, "version_id": version, "reference_count": len(entries)})
    return {"papers": summary, "links": list(_links(papers, indexes))}
