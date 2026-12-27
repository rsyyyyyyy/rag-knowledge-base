"""Controlled omissions in frozen T3-1 results. Fixture keys are question.MMRank, not tool calls."""
import json
import re
from types import SimpleNamespace

from benchmark_t3_assessment import TESTS, metadata
from t3_assessment import prepare

CASES = json.loads((TESTS/"t3_tool_cases.json").read_text(encoding="utf8"))


def block(data, key):
    number, rank = map(int, key.split("."))
    group = data["tests"][number-1]["groups"][0]
    return group["stages"]["mmr"][rank-1]


def build(original, data, catalog):
    extra, headings = metadata(catalog, data["chunks"])
    index = {}
    for case in CASES:
        first, reserve = case["first"], case["reserve"]
        selected = [block(data, ref) for ref in first+reserve]
        if len(set(selected)) != len(selected) or len({extra[k]["document_id"] for k in selected}) != 1:
            raise ValueError("Invalid source selection")
        hits = []
        for key in selected:
            c = data["chunks"][key]
            # No original rank for the new question. Do not transfer unrelated retrieval scores.
            hits.append(dict(filename=c["paper"], child_id=key, parent_block_id=c["parent"],
                             section_title=c["section"], page_start=c["page"]-1, content=c["content"],
                             tokens=c["tokens"], rank_signals={}, **extra[key]))
        b = SimpleNamespace(first=hits[:len(first)], reserve=hits[len(first):], candidates=hits,
                            query=case["query"], keywords=case["keywords"])
        payload, handles = prepare(case["question"], b, headings)
        record = dict(payload=payload, handles=handles)
        expected(case, data, record)
        index[case["id"]] = record
    return index


def expected(case, data, record):
    """Check the intended location in the static manifest without opening it through an agent."""
    tag = case["action"]
    if tag == "read_visual":
        return next(o["id"] for o in record["payload"]["visuals"]
                    if f"{o['kind']} {o['number']}" == case["target"])
    children = data["chunks"]
    key = block(data,case["target"])
    items = {v[1]:name for name,v in record["handles"].items() if name.startswith(("E","C"))}
    parents = {children[k]["parent"] for k,label in items.items() if label.startswith("E")}
    if tag == "read_parent":
        held = block(data,case["held"])
        if (not items[key].startswith("E") or held in items or
                children[held]["parent"] != children[key]["parent"]):
            raise ValueError("Invalid parent holdout")
        return items[key]
    if children[key]["parent"] in parents:
        raise ValueError("Answer also available via parent")
    if tag == "read_candidates" and items[key].startswith("C"):
        return items[key]
    if tag == "search_evidence" and key not in items:
        return children[key]["section"]
    raise ValueError("Invalid omission")


def score(case, data, record, result):
    prediction = json.loads(result["raw"])
    action = case["action"]
    wanted = expected(case,data,record)
    targets = prediction.get("targets") or []
    tool = prediction.get("action")==action and prediction.get("sufficient") is False
    if action == "search_evidence":
        terms = prediction.get("query","")+" "+" ".join(prediction.get("keywords") or [])
        outline = {s["id"]:s["title"] for s in record["payload"]["outline"]}
        match = (all(re.search(term,terms,re.I) for term in case["terms"])
                 and (not targets or any(outline.get(t) == wanted for t in targets)))
    else:
        match = wanted in targets
    return dict(tool=tool, target=tool and match, expected=wanted,
                executable=tool and match and not result["errors"])
