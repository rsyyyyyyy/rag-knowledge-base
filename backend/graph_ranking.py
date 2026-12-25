"""Match bibliographic identities and rank explainable one-hop paper relations."""
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from metadata_enrichment import normalize_doi
from online_papers import describe
from research_discovery import _tokens
from search_text import normalized


def compact(value):
    return re.sub(r"[\W_]+", "", normalized(value or ""))


def work_id(value):
    token = (value or "").rstrip("/").rsplit("/", 1)[-1]
    return token if re.fullmatch(r"W\d{1,24}", token) else ""


def public_paper(work):
    paper = describe(work)
    paper["can_download"] = bool(paper.pop("pdf_candidates"))
    paper["abstract"] = paper["abstract"][:5500]
    paper["venue"] = (((work.get("primary_location") or {}).get("source") or {}).get("display_name") or "")
    return paper


def _surname(paper):
    if not paper.get("authors"):
        return ""
    name = paper["authors"][0].split(",")[0].split()
    return compact(name[-1]) if name else ""


def identity(a, b):
    """A short acronym alone or a conflicting author cannot resolve a title."""
    doi = normalize_doi(a.get("doi"))
    if doi and doi == normalize_doi(b.get("doi")):
        return True
    left, right = compact(a["title"]), compact(b["title"])
    if min(len(left), len(right)) < 8:
        return False
    if a.get("year") and b.get("year") and abs(a["year"] - b["year"]) > 2:
        return False
    author = _surname(a)
    if author and _surname(b) and author != _surname(b):
        return False
    if left == right:
        return bool(author and author == _surname(b)) or len(left) >= 19 or len(re.findall(r"[\u3400-\u9fff]", left)) >= 9
    return (bool(author) and author == _surname(b) and min(len(left), len(right)) >= 19
            and SequenceMatcher(None, left[:400], right[:400]).ratio() >= .94)


def _tokens_of(value):
    # Include non-Latin title terms even if the local full-text tokenizer
    # has no dictionary for that script.
    words = set(_tokens(value)).union(re.findall(r"[^\W\d_a-z\u3400-\u9fff]{3,}", normalized(value)))
    return words - {"multi", "but", "however", "their", "which", "when", "been", "such", "compared",
                    "system", "systems", "model", "models", "different", "novel", "task", "tasks"}


def directions(seeds):
    """Cluster only on specific, repeated tasks or multiple shared title words."""
    topics = [{f["label"] for f in p["facts"] if f["kind"] == "topic" and f["role"] == "studies"}
              for p in seeds]
    terms = [_tokens_of(p["title"]) for p in seeds]
    groups = []
    for i, seed in enumerate(seeds):
        for group in groups:
            shared = group["terms"] & terms[i]
            tasks = group["topics"] & topics[i]
            if tasks or (len(shared) >= 2 and len(shared) / max(1, len(terms[i])) >= .23):
                group["topics"], group["terms"] = tasks, shared
                group["ids"].append(seed["id"])
                break
        else:
            groups.append({"ids": [seed["id"]], "topics": topics[i], "terms": terms[i], "seed": seed})
    for g in groups:
        seed = g.pop("seed")
        topics, words = sorted(g.pop("topics")), g.pop("terms")
        overlap = [t for t in _tokens(seed["title"]) if t in words]
        keywords = list(dict.fromkeys(overlap if len(g["ids"]) > 1 and len(overlap) >= 2 else seed["keywords"]))
        g["name"] = " · ".join(topics[:2] or keywords[:3]) or seed["title"][:44]
        g["query"] = " ".join(keywords[:4 if len(g["ids"]) > 1 else 2])[:140] or g["name"]
    return groups


def _label_pattern(label):
    # Permit "Name 2.0" / "Name2.0" but not "Name20", "Name2.0-OOD" or "Other-Name".
    pieces = re.findall(r"[^\W_]+(?:\.\d+)*", normalized(label))
    if not pieces or len(compact(label)) < 3:
        return None
    pattern = r"[\s_\-‐‑–]*".join(re.sub(r"(?<=[a-z])(?=\d)", r"\\s*", re.escape(p)) for p in pieces)
    return re.compile(r"(?<![a-z0-9_\-‐‑–])" + pattern +
                      r"(?![a-z0-9]|\.\d|[\s_\-‐‑–]+v?\d|[_\-‐‑–][a-z])")


def _label_in(text, label):
    pattern = _label_pattern(label)
    return bool(pattern and pattern.search(normalized(text)))


_RESOURCE = r"(?:\b(?:data\s*set|benchmark|corpus)\b|语料库|数据集|基准)"
_METHOD = r"(?:\b(?:method|model|network|framework|algorithm|approach|architecture)\b|方法|模型|网络|算法|框架)"
_DECLARE = re.compile(
    r"\b(?:we|this (?:paper|work|study))\s+(?:(?:first|also|here|publicly)\s+)?"
    r"(?:introduce|propose|present|release|construct|develop)s?\b|"
    r"(?:本文|我们|本研究)(?:首次|还)?(?:发布|构建|提出|介绍|开发)了?")
_MODIFIERS = r"(?:(?:a|an|the|our|new|novel|first|large-scale|public|open|multilingual|multimodal)\b\s*|一种|一个|首个|新的|全新)*"


def _declares_name(before, name, after, dataset):
    # Match the direct object of a declaration, not another name later in the
    # same sentence (e.g. "we propose X and compare it with Y on Z").
    before = before.strip().rstrip('“"《')
    after = after.lstrip('”"》) ,:的')
    kind = _RESOURCE if dataset else _METHOD
    typed = bool(re.match(_MODIFIERS + _RESOURCE, after)
                 or re.search(_RESOURCE, before) or re.search(_RESOURCE + "$", name))
    if typed != dataset:
        return False
    if re.fullmatch(_MODIFIERS + r"(?:" + kind + r"(?: named| called|名为|称为)?)?", before):
        return True
    # Expanded technical name immediately followed by its parenthesized acronym.
    return (before.endswith("(") and bool(re.search(kind, before))
            and not re.search(r"[,;:。；.]|\b(?:on|using|against|compar\w*|evaluat\w*|based|test\w*|for)\b|"
                              r"对比|基于|采用|使用|评估|测试|在", before))


def _is_origin(paper, label, dataset):
    pattern = _label_pattern(label)
    if not pattern:
        return False
    title = normalized(paper.get("title") or "").strip()
    match = pattern.match(title)
    if match:
        # A self-identifying title must describe the named object itself.
        kind = _RESOURCE if dataset else _METHOD
        if re.match(r"\s*[:—-]\s*" + _MODIFIERS + kind, title[match.end():]):
            return True
    for text in (title, normalized(paper.get("abstract") or "")):
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 180):match.start()]
            declarations = list(_DECLARE.finditer(prefix))
            if declarations and _declares_name(prefix[declarations[-1].end():], match[0], text[match.end():], dataset):
                return True
    return False


def _ref_for(seed, paper):
    doi = normalize_doi(paper.get("doi"))
    title = compact(paper["title"])
    references = seed["references"]
    if doi:
        exact = next((r for r in references if normalize_doi(r["doi"]) == doi or
                      (r.get("arxiv") and doi == "10.48550/arxiv." + r["arxiv"])), None)
        if exact:
            return exact
    matches = [r for r in references if len(title) >= 16 and compact(r["title"]) == title]
    if len(matches) != 1 or (doi and normalize_doi(matches[0]["doi"])):
        return None
    return matches[0]


def _evidence(seed, paper, refs, work, common_words, topic_requested):
    result = []
    sid = seed["id"]
    local = _ref_for(seed, paper)
    seed_work = work_id(work.get("id"))
    def add(kind, label, detail, proof=None, ids=None):
        result.append({"seed_id": sid, "kind": kind, "label": label, "detail": detail,
                       "proof": proof, "ids": ids or []})
    if local or paper["id"] in seed["ref_ids"]:
        add("reference", "引用了这篇", "本地参考文献中的 DOI 或完整题名匹配" if local else "OpenAlex 收录了这条参考文献",
            local and local.get("proof"), [seed_work] if seed_work else [])
    if seed_work and seed_work in refs:
        add("cited", "后续引用", "这篇候选文献的参考文献包含种子论文", ids=[paper["id"]])
    shared = sorted(refs.intersection(seed["ref_ids"]))
    if len(shared) >= 2:
        add("shared", "共同参考文献", f"两篇论文共同引用了 {len(shared)} 篇文献", ids=shared[:5])
    for fact in seed["facts"]:
        label = fact["label"]
        if fact["kind"] == "method" and fact["role"] == "compares":
            numbered = local and local.get("number") in fact.get("reference_numbers", [])
            if numbered or _is_origin(paper, label, False):
                add("baseline", "对比基线", f"种子论文将 {label} 列为基线" + ("，对应参考条目编号一致" if numbered else "，候选题名或摘要声明该方法"),
                    fact["proof"])
        elif fact["kind"] == "dataset" and fact["role"] == "uses":
            if _is_origin(paper, label, True):
                add("benchmark", "基准来源", f"种子使用 {label}，候选题名或摘要介绍该基准", fact["proof"])
            elif _label_in(paper["title"] + " " + paper["abstract"], label):
                add("topic", "基准线索", f"种子使用 {label}，候选题名或摘要提到它，实验设置待核对", fact["proof"])
    if common_words and (len(common_words) >= 2 or topic_requested):
        add("topic", "主题相近", "题名或摘要关键词重合 · " + "、".join(common_words[:5]))
    return result


def rank(seeds, library, works, resolved, query_hits):
    """Use the maximum per seed, never count several facts from one seed as votes."""
    existing = library + seeds
    known_dois = {normalize_doi(p.get("doi")) for p in existing} - {""}
    excluded = {work_id(w["id"]) for w in resolved.values()}
    for seed in seeds:
        seed["ref_ids"] = set(filter(None, map(work_id, resolved.get(seed["id"], {}).get("referenced_works") or [])))
    candidates = []
    by_title = defaultdict(list)
    seen_dois = set()
    for key, raw in works.items():
        doi = normalize_doi(raw.get("doi"))
        if not key or not raw.get("title") or key in excluded or doi and doi in (known_dois | seen_dois):
            continue
        try:
            paper = public_paper(raw)
        except (KeyError, AttributeError, TypeError, ValueError):
            continue
        title = compact(paper["title"])
        if any(identity(p, paper) for p in existing if compact(p["title"]) == title) or any(
                identity(p, paper) for p in by_title[title]):
            continue
        by_title[title].append(paper)
        if doi:
            seen_dois.add(doi)
        candidates.append(paper)

    # Weighted title / abstract similarity. IDF discounts high-frequency words
    # in this result set. The score is used only for ordering, never as evidence.
    docs = seeds + candidates
    freq = Counter()
    vectors = {}
    titles = {}
    for paper in docs:
        title_words = _tokens_of(paper["title"])
        titles[paper["id"]] = title_words
        body_words = _tokens_of(paper.get("abstract", "")[:1800])
        words = {t: 4 if t in title_words else 1 for t in title_words | body_words}
        freq.update(words.keys())
        vectors[paper["id"]] = words
    for vector in vectors.values():
        for word in vector:
            vector[word] *= 1 + math.log((len(docs) + 1) / (freq[word] + 1))
        norm = math.hypot(*vector.values()) or 1
        for word in vector:
            vector[word] /= norm

    weights = {"reference": 5, "cited": 5, "shared": 2, "baseline": 8, "benchmark": 8, "topic": 1}
    ranked = []
    for paper in candidates:
        pid = paper["id"]
        refs = set(filter(None, map(work_id, works[pid].get("referenced_works") or [])))
        rels, scores = [], []
        for seed in seeds:
            sid = seed["id"]
            a, b = vectors[sid], vectors[pid]
            overlap = {w: a[w]*b[w] for w in a.keys() & b.keys()}
            similarity = sum(overlap.values())
            # Filter weak cross-field matches on boilerplate abstract words.
            # A keyword hit alone does not establish a link to every seed.
            in_both_titles = titles[sid] & titles[pid]
            terms = sorted((w for w in overlap if w in in_both_titles or len(docs) < 10 or freq[w] <= len(docs) * .5),
                           key=lambda t: (-overlap[t], t))
            hit = pid in query_hits.get(sid, set())
            strong_overlap = sum(overlap[w] for w in terms) >= (.06 if hit else .12)
            evidence = _evidence(seed, paper, refs, resolved.get(sid, {}), terms if strong_overlap else [], hit)
            if not evidence:
                continue
            strong = max(weights[r["kind"]] for r in evidence)
            scores.append(strong + min(similarity * 10, 5))
            rels.extend(evidence)
        if not scores:
            continue
        rels.sort(key=lambda r: -weights[r["kind"]])
        score = max(scores) + .52 * (sum(scores) - max(scores))
        ranked.append((score, {**paper, "relations": rels}))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [paper for _, paper in ranked]
