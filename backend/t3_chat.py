"""Live T3 orchestration. Use the configured answer client and the scoped child index.

Only public step counts and resolved, version-pinned sources leave this module.
The planner's view, images, raw JSON and draft answers stay local to the request.
"""
from dataclasses import dataclass
import json
import re

from scoped_reading import ReadingUnavailable, _sections, bind_citations
from t3_loop import run_loop
from t3_retrieval import _scope
from t3_sources import grounded_sources
from t3_supplement import EvidencePool


@dataclass
class Review:
    sources: list
    notes: str
    report: dict
    tokens: int
    terminal_text: str = ""
    fallback: str = ""


_CHANGED = "检索期间文献范围或版本发生变化，请重新提问。"
_STAGES = {
    "read_parent": "已补读相邻原文，正在核对上下文",
    "read_candidates": "已补读候补片段，正在核对证据",
    "search_evidence": "已按缺失信息重新检索，正在核对结果",
    "read_visual": "已读取图表或公式，正在核对原文",
}
_STOP = {
    "invalid": "本轮证据核验未通过，暂时无法给出可靠结论。请缩小问题范围后重试。",
    "limit": "本轮检索已达到上限，现有证据不足以确认结论。",
    "stalled": "继续检索未获得新的有效依据，暂时无法确认结论。",
    "empty": "在当前范围内没有检索到可核对的原文。",
}


def _seed(db, batch, question, section, names, active):
    """Restrict both initial and follow-up reads to the authorized paper/section."""
    headings, allowed_by_doc = {}, {}
    for hit in batch.candidates:
        doc = hit["document_id"]
        if doc not in batch.document_ids or active.get(doc) != (hit["generation"], hit["version_id"]):
            raise ReadingUnavailable(_CHANGED)
        if doc not in headings:
            rows = db.execute("""SELECT id,title,parent_id FROM document_sections
                         WHERE doc_id=? AND generation=? AND version_id=? ORDER BY position,id""",
                              (doc, *active[doc])).fetchall()
            allowed = _sections(rows, "section" if section else "document", section, names[doc])
            allowed_by_doc[doc] = allowed
            headings[doc] = [(key, title) for key, title, _ in rows if key in allowed]
        if hit["section_id"] not in allowed_by_doc[doc]:
            raise ReadingUnavailable(_CHANGED)
    return EvidencePool.from_batch(db, question, batch, headings, section).seed


def _clean(text):
    # Planner aliases have no meaning across papers or across chat turns.
    text = re.sub(r"\[ID[:：]\s*\d+\]|\[\d+\]\(#evidence-\d+\)", "", text, flags=re.I)
    text = re.sub(r"(?<![A-Za-z0-9_])E\d+\.\d+(?![A-Za-z0-9_])", "", text)
    text = re.sub(r"(?<![A-Za-z0-9_])E\d+(?=\s*(?:段落|片段|原文|子块|中提到))", "", text)
    text = re.sub(r"(原文|片段|段落|子块|证据)\s*E\d+(?![A-Za-z0-9_])", r"\1", text)
    # Keep real version names such as DeepSeek V3. Remove only marked visual aliases.
    text = re.sub(r"[（(\[]\s*[EV]\d+(?:\s*[,、]\s*[EV]\d+)*\s*[）)\]]", "", text)
    return re.sub(r"[（(\[][\s、,，和及]*[）)\]]", "", text).strip()


def _links(numbers):
    return " ".join(f"[ID:{n}]" for n in dict.fromkeys(numbers))


def _format_group(result, numbers):
    cause = result["steps"][-1]["termination"]
    if cause in _STOP:
        return _STOP[cause], []
    facts = []
    for p in result["points"]:
        ids = list(dict.fromkeys(n for tag in p["refs"] for n in numbers[tag]))
        facts.append(dict(state=p["state"], finding=_clean(p["finding"]), sources=ids))
    if cause == "stop":
        # Preserve a deliberate abstention. Do not ask a second model to fill in a missing value.
        conflict = result["status"] == "conflict"
        text = _clean(result["notice"])
        ids = [n for p in facts if not conflict or p["state"] == "conflict" for n in p["sources"]]
        return (("**证据冲突**　" if conflict else "**依据不足**　") + text + " " + _links(ids)).strip(), facts
    if not facts or any(not p["sources"] for p in facts):
        raise ReadingUnavailable("未能核实本轮回答的原文位置，请重试。")
    return "\n\n".join(p["finding"]+" "+_links(p["sources"]) for p in facts), facts


def assess_retrieval(task, retrieval, service, scope, client, model, uploads, *, progress=None):
    """Respect T3-1 grouping. Each per-document assessment gets an isolated alias space."""
    with service.ingestion.index_lock:
        docs, active = _scope(task, service, scope)
    names = {k:meta["filename"] for k,meta in docs.items()}
    if set(retrieval.document_ids) != set(names):
        raise ReadingUnavailable(_CHANGED)
    sources, notes, outcomes, summaries = [], [], [], []
    tokens = tools = calls = 0
    have_answer = False
    for i, batch in enumerate(retrieval.batches):
        separate = task.coverage == "per_document"
        doc = batch.document_ids[0] if separate else None
        if set(batch.document_ids) - active.keys():
            raise ReadingUnavailable(_CHANGED)
        name = names[doc] if separate else ""
        prefix = f"《{name}》\n\n" if name else ""
        if not batch.first:
            outcomes.append(prefix + _STOP["empty"])
            notes.append(dict(paper=name, status="empty", facts=[]))
            summaries.append(dict(termination="empty", tools=0, calls=0))
            continue
        query = next((q for q in task.queries if q.document_id == doc), task.queries[0])
        question = task.question
        if separate and len(retrieval.batches) > 1:
            question += (f"\n本轮只核实《{name}》中与上述问题相关的事实，检索目标为 {batch.query}。"
                         "其余文献将单独核实，跨文献比较由最后一步完成。")
        label = f"第 {i+1}/{len(retrieval.batches)} 篇，" if len(retrieval.batches)>1 else ""
        if progress:
            progress("assessment", label+"正在核对首批原文", tools)

        def on_step(step):
            if progress and "event" in step:
                stage = step["action"]
                progress(stage, label+_STAGES[stage], tools+step["executed"])

        with service.catalog.connect() as db:
            db.execute("PRAGMA query_only=ON")
            try:
                seed = _seed(db, batch, question, query.section, names, active)
                result = run_loop(db, seed, service.ingestion.child_index, uploads,
                                  client, model, on_step=on_step)
            except ReadingUnavailable:
                raise
            except LookupError as exc:
                raise ReadingUnavailable(_CHANGED) from exc
            cause = result["steps"][-1]["termination"]
            refs = {}
            if cause in ("finish", "stop"):
                items, refs = grounded_sources(db, result, {k:names[k] for k in batch.document_ids},
                                               start=len(sources)+1)
                sources.extend(items)
        text, facts = _format_group(result, refs)
        outcomes.append(prefix + text)
        notes.append(dict(paper=name, status=result["status"], termination=cause, facts=facts,
                          boundary="" if cause=="finish" else text))
        have_answer |= cause == "finish"
        tokens += result["usage"]["total_tokens"]
        tools += result["tool_count"]
        calls += len(result["steps"])
        summaries.append(dict(status=result["status"], termination=cause, tools=result["tool_count"],
                              rejected=sum(bool(s["errors"]) for s in result["steps"]),
                              calls=len(result["steps"]), actions=[s["action"] for s in result["steps"]
                                                                  if "event" in s]))
        del result
    with service.ingestion.index_lock:
        current, versions = _scope(task, service, scope)
        if versions != active or current.keys() != docs.keys():
            raise ReadingUnavailable(_CHANGED)
    if retrieval.unavailable:
        outcomes.append("正文索引暂不可用的文献有 " + "、".join(retrieval.unavailable))
    fallback = "\n\n".join(outcomes) or _STOP["empty"]
    report = dict(mode="agent", tool_count=tools, model_calls=calls, tokens=tokens,
                  groups=summaries, evidence_count=len(sources))
    return Review(sources, json.dumps(notes, ensure_ascii=False, separators=(",",":")),
                  report, tokens, terminal_text="" if have_answer else fallback, fallback=fallback)


def bind_review(answer, sources, review):
    """Never publish guessed IDs. Fall back to pre-bound facts when generation lost its links."""
    bound = bind_citations(answer, sources, direct=False)
    if sources and review.fallback and (not bound[1] or bound[3]["rejected"]):
        bound = bind_citations(review.fallback, sources, direct=False)
        bound[3]["used_checked_facts"] = True
    return bound
