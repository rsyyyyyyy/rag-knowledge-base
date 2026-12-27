"""Local reading suggestions. Keep verifiable relationships separate from text similarity."""
import math
import re
from collections import Counter, defaultdict

from search_text import normalized


def _key(value):
    return re.sub(r"\s+", "", normalized(value)).replace("‑", "-")


def _facts(entities, links):
    nodes = {n["id"]: n for n in entities}
    facts = defaultdict(dict)
    # Only the same, evidenced role on both sides establishes a shared resource.
    for link in links:
        node = nodes.get(link["target"])
        if not node or not link.get("proof"):
            continue
        kind, verb = node["kind"], link["kind"]
        if kind == "dataset" and link.get("dataset_role") == "pretraining":
            continue
        if (kind, verb) not in {("topic", "studies"), ("method", "uses"), ("dataset", "uses"),
                                ("problem", "addresses")}:
            continue
        facts[link["source"]][kind, _key(node["label"])] = {
            "name": node["label"], "proof": link["proof"], "question": link.get("question"),
            "question_origin": link.get("question_origin"),
            "usage": link["label"] if kind == "dataset" and link.get("dataset_role") else None,
        }
    return facts


def _interest(queries, paper, vector, facts, tokenize):
    # Support fields whose papers are in English but whose local graph labels are Chinese.
    fields = [paper["title"], paper["filename"], *paper["tags"]]
    candidates = [(_key(value), set(tokenize(value)), None, 0) for value in fields]
    for (kind, _), fact in facts.items():
        for value in (fact["name"], fact["question"]):
            if value:
                candidates.append((_key(value), set(tokenize(value)), fact, .2 if kind == "topic" else .1))
    best = None
    for query, words in queries:
        compact = _key(query)
        if not compact or compact.isnumeric():
            continue
        # A numbered benchmark must not match a different release by a partial token.
        numbered = bool(re.search(r"[a-z]\d", compact))
        for field, terms, fact, bonus in candidates + [("", set(vector), None, 0)]:
            hits = words & terms
            exact = compact == field or (
                len(compact) > 1 and not compact.isascii() and compact in field and not numbered)
            if numbered:
                exact = bool(re.search(r"(?<![a-z0-9])" + re.escape(compact) + r"(?![\d.-])", field)) or compact == field
            if not exact and (numbered or not hits or all(t[0].isdigit() for t in hits)
                              or len(hits) < math.ceil(len(words) * 2 / 3)):
                continue
            relevance = 1.0 if exact else len(hits) / len(words)
            label = fact["name"] if fact else query if exact else "、".join(sorted(hits)[:4])
            score = relevance + bonus
            if not best or score > best[0]:
                best = score, label, [fact["proof"]] if fact else []
    return best


def rank_papers(papers, vectors, edges, entities, links, interests, seed_id, tokenize):
    by_id = {p["id"]: p for p in papers}
    seen = [p["id"] for p in papers if p["read"]][:8]
    favorites = [p["id"] for p in papers if p["favorite"]][:12]
    seeds = {key: 1 / (1 + i / 5) for i, key in enumerate(seen)}
    seeds.update({key: 1.15 for key in favorites})
    if seed_id:
        seeds = {seed_id: 1.0} if seed_id in by_id else {}
    facts = _facts(entities, links)
    profile = Counter()
    for key in seeds or by_id:
        for (kind, _), fact in facts[key].items():
            if kind in ("topic", "dataset"):
                profile[fact["name"]] += seeds.get(key, 1)
    if not profile:
        for key, weight in seeds.items():
            for word, value in vectors[key].items():
                profile[word] += value * weight

    queries = [(q.strip(), set(tokenize(q))) for q in re.split("[,，、;；\n]", interests) if q.strip()]
    requested = {_key(q) for q, _ in queries}
    # When a query names a specific resource, only that resource qualifies for its goal.
    requested_resources = defaultdict(set)
    for resources in facts.values():
        for kind, name in resources:
            if kind in ("dataset", "method") and name in requested:
                requested_resources[kind].add(name)
    pairs = defaultdict(list)
    for edge in edges:
        a, b = edge["from"], edge["to"]
        if a in seeds:
            pairs[a, b].append(edge)
        if b in seeds:
            pairs[b, a].append(edge)

    ranked = []
    for key, paper in by_id.items():
        if key == seed_id:
            continue
        signals = {}
        origins = defaultdict(set)

        def add(kind, weight, label, proofs, origin=None):
            if origin:
                origins[kind, label].add(origin)
                weight *= .75 + .25 * seeds[origin]
            if kind not in signals or signals[kind][0] < weight:
                signals[kind] = weight, {"kind": kind, "label": label, "origin": origin, "proofs": proofs}

        if queries:
            match = _interest(queries, paper, vectors[key], facts[key], tokenize)
            if match:
                weight, label, proofs = match
                add("interest", 4 * weight, label, proofs)
        for origin in seeds:
            source = by_id[origin]
            if origin == key or (source["doi"] and source["doi"] == paper["doi"]):
                continue
            for identity, fact in facts[key].items():
                kind = identity[0]
                other = facts[origin].get(identity)
                if not other or kind not in ("dataset", "method", "topic"):
                    continue
                # Keep names and both proofs paired. Never promote a mention to a benchmark.
                strength = {"dataset": 2.6, "method": 1.45, "topic": 1.6}[kind]
                if requested_resources[kind]:
                    if identity[1] not in requested_resources[kind]:
                        continue
                    strength += 1
                label = fact["name"]
                if kind == "dataset" and fact["usage"] and other["usage"] and fact["usage"] != other["usage"]:
                    label += f"（本篇{fact['usage']}，起点{other['usage']}）"
                add(kind, strength, label, [fact["proof"], other["proof"]], origin)
            for link in pairs[origin, key]:
                kind = link["kind"]
                if kind == "citation":
                    direction = "foundation" if link["from"] == origin else "followup"
                    add(direction, 3.0, link["details"][0], [link["proof"]], origin)
                elif kind == "topic":
                    add("similar", min(1, link["weight"] * 2), "、".join(link["details"][:3]), [], origin)
                elif kind == "shared":
                    add("term", .5, link["details"][0], link["examples"], origin)
                # A shared author name alone is not a reason to recommend a paper.

        if "topic" in signals:
            signals.pop("similar", None)
        if "term" in signals and any(
                _key(signals["term"][1]["label"]) == _key(signals[k][1]["label"])
                for k in ("dataset", "method") if k in signals):
            signals.pop("term")
        if not signals or (seed_id and not any(s[1]["origin"] for s in signals.values())):
            continue
        reasons, evidence = [], []
        for _, signal in sorted(signals.values(), key=lambda s: -s[0]):
            kind, source_id = signal["kind"], signal["origin"]
            signal["count"] = len(origins[kind, signal["label"]])
            evidence.append(signal)
            if not source_id:
                reasons.append("研究兴趣相关 · " + signal["label"])
            else:
                origin_type = "指定" if seed_id else "收藏" if source_id in favorites else "最近阅读"
                relation = {"foundation": "引用了本篇", "followup": "被本篇引用", "topic": "研究方向相同",
                            "dataset": "共用数据集", "method": "共用方法", "term": "共同提及",
                            "similar": "主题词相近"}[kind]
                reasons.append(f"{origin_type}《{by_id[source_id]['title'][:36]}》 · {relation} · {signal['label']}")
        # Repetition across history is capped, so popular papers cannot crowd out a direct match.
        score = sum(weight + .12 * min(3, max(0, signal["count"]-1)) for weight, signal in signals.values())
        item = {"id": key, "signals": evidence, "reasons": reasons[:3]}
        problem = next((f for f in facts[key].values() if f["question"]), None)
        if problem:
            item.update(question=problem["question"], question_proof=problem["proof"],
                        question_origin=problem["question_origin"])
        priority = ("interest" not in signals, paper["read"], -score, -(paper["year"] or 0), key)
        ranked.append((priority, item))

    results, dois = [], set()
    for _, item in sorted(ranked, key=lambda row: row[0]):
        doi = by_id[item["id"]]["doi"]
        if doi and doi in dois:
            continue
        if doi:
            dois.add(doi)
        results.append(item)
    return {"recommendations": results, "profile": [word for word, _ in profile.most_common(5)],
            "recent": len(seen), "favorites": len(favorites), "seed_id": seed_id}
