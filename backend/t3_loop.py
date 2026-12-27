"""Bounded multi-turn tool use over one request-local evidence pool."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import re
from time import perf_counter

import t3_expansion as tools
from t3_loop_policy import Guard, Limits
from t3_planner import PROMPT, ask, verify
from t3_supplement import EvidencePool


def _refs(decision):
    if not decision:
        return []
    refs = dict.fromkeys(r for p in decision.points for r in p.refs)
    if decision.reference.status == "identified":
        refs[decision.reference.ref] = None
    if decision.difference:
        refs.update(dict.fromkeys([decision.difference.left_ref,decision.difference.right_ref]))
    return list(refs)


def _titles(db, pool):
    """Navigation metadata only. The most-linked section owns the index entry.

    Never register an executable V handle until a returned child links to it.
    """
    aliases = {tuple(pool.handles[s["id"]]):s["id"] for s in pool.current["payload"]["outline"]}
    result = {}
    for doc, (generation, version) in pool.versions.items():
        for key, number, kind, label, section, page in db.execute("""
            SELECT v.id, v.number, v.kind, v.label, b.section_id, v.page_index
            FROM visual_objects v JOIN block_visual_links l ON l.object_id=v.id
            JOIN reading_blocks b ON b.id=l.block_id AND b.generation=v.generation
            JOIN document_sections s ON b.section_id=s.id AND s.generation=b.generation
            WHERE s.doc_id=? AND s.version_id=? AND b.generation=? AND b.parent_block_id IS NOT NULL
              AND v.kind IN ('table','figure')
            GROUP BY v.id,b.section_id
            ORDER BY v.page_index,v.position,COUNT(DISTINCT b.id) DESC,s.position""",
            (doc,version,generation)):
            sid = aliases.get((doc,section))
            if not sid or not label:
                continue
            text = re.sub(r"^(?:fig(?:ure)?\.?|table)\s*[\w.-]+[:.]?\s+","",label,flags=re.I)
            title = re.split(r"(?<=[.!?。])\s+",text)[0][:105]
            result.setdefault(key,dict(section=sid,kind=kind,number=number,title=title,page=page+1))
    return result


def _discover(db, pool, hits):
    """Keep the figure/table index of the ranked shortlist, never its unread text.

    Results outside the first three can be useful pointers to a figure or table.
    Expose an index entry only when the child and object have a verified link.
    """
    seen = {v[1] for k,v in pool.handles.items() if k.startswith("V")}
    new = []
    for rank, h in enumerate(hits,1):
        doc, key = h["document_id"],h["child_id"]
        gen,version = pool.versions[doc]
        if (h["generation"],h["version_id"]) != (gen,version) or (doc,h["section_id"]) not in pool.scope:
            raise ValueError("Outside retrieval scope")
        rows = db.execute("""SELECT DISTINCT v.id,v.kind,v.number,v.page_index
                 FROM visual_objects v JOIN block_visual_links l ON v.id=l.object_id
                 JOIN reading_blocks b ON b.id=l.block_id AND b.generation=v.generation
                 WHERE b.id=? AND b.section_id=? AND v.generation=?
                 ORDER BY v.page_index,v.id""",(key,h["section_id"],gen))
        for oid, kind, number, page in rows:
            if oid in seen or (h.get("object_id") and oid!=h["object_id"]):
                continue
            vid = "V"+str(1+sum(k.startswith("V") for k in pool.handles))
            entry = dict(id=vid,kind=kind,number=number,page=page+1,linked=[],via_search=rank,
                         lane="table" if h.get("object_id") else "child")
            pool.handles[vid] = [doc,oid]
            pool.current["original"]["handles"][vid] = [doc,oid]
            pool.visual_anchors[vid] = (doc,key,h["parent_block_id"])
            pool.current["original"]["payload"]["visuals"].append(dict(entry))
            pool.current["payload"]["visuals"].append(entry)
            seen.add(oid)
            new.append(entry)
            if len(new)>=10:
                return new
    return new


def _object_hints(db, pool, titles):
    # Match existing query terms only. No extracted values or raw captions
    # from an unopened object are added to evidence.
    payload = pool.current["payload"]
    terms = set(re.findall(r"[a-z][a-z0-9-]{3,}",(payload["query"]+" "+payload["question"]).lower()))
    terms -= {"from","what","which","compare","figure","table","this","with","that","configuration"}
    if not any("hits" not in t for t in titles.values()):
        return
    for gen, _ in pool.versions.values():
        for key,label,text in db.execute("SELECT id,label,content FROM visual_objects WHERE generation=?",(gen,)):
            info = titles.get(key)
            if not info or "hits" in info:
                continue
            head = (label or "").lower()
            body = (text or "").lower()
            info.update(hits=sorted(t for t in terms if t in head or t in body)[:8],
                        caption_hits=sorted(t for t in terms if t in head)[:8],
                        measurements=bool(re.search(r"\d\s*(?:±|%)",body)))


def _table_lane(db,pool,titles):
    """Supplement a text search with up to three scoped table anchors.

    Score exact matches to original terms in the object index. No values, labels
    or unranked child bodies are admitted as evidence by this metadata search.
    """
    options = []
    for oid, t in titles.items():
        if t["kind"]!="table" or len(t.get("hits",[]))<2 or not t["measurements"]:
            continue
        doc,sid = pool.handles[t["section"]]
        gen, version = pool.versions[doc]
        row = db.execute("""SELECT b.id,b.parent_block_id FROM reading_blocks b
              JOIN block_visual_links l ON l.block_id=b.id
              WHERE b.generation=? AND b.section_id=? AND b.parent_block_id IS NOT NULL
              AND l.object_id=? ORDER BY b.start_char,b.id LIMIT 1""",(gen,sid,oid)).fetchone()
        if row:
            options.append(dict(child_id=row[0],parent_block_id=row[1],document_id=doc,
                                generation=gen,version_id=version,section_id=sid,object_id=oid,
                                score=len(t["hits"])+len(t["caption_hits"])))
    return sorted(options,key=lambda h:-h["score"])[:3]


def _unverified_factors(msg, sources):
    """Guard superlatives against a local result from only one experimental setting.

    Connect the actual definition of 'best' in a figure's text to other
    measurement tables using consecutive content words, not guessed values.
    """
    if not re.search(r"\b(best|highest|maximum|lowest|minimum)\b|最[优高低佳大小]",
                     msg["question"]+" "+msg["query"],re.I):
        return []
    figures = {o["id"] for o in msg["read_objects"] if o["kind"]=="figure"}
    if not figures:
        return []
    def terms(text):
        text = re.sub(r"(\w)-\s+([a-z])",r"\1-\2",text.lower())
        return re.findall("[a-z]{4,}",text)
    result = []
    for uid, raw in sources.items():
        if not uid.startswith("E") or not re.search(r"\b(best|highest|lowest|maximum|minimum)\b",raw,re.I):
            continue
        words = terms(raw)
        phrases = set(zip(words,words[1:]))
        for v in msg["visuals"]:
            if not v.get("measurements") or v["kind"]!="table" or len(v.get("hits",[]))<2:
                continue
            title = terms(v["title"])
            matched = phrases.intersection(zip(title,title[1:]))
            if matched:
                result.append(dict(source=uid,unread=v["id"],factor=" ".join(sorted(matched)[0])))
    return result


def _coverage(pool, guard, fresh):
    """Report actual coverage, not a claim that the paper has been read in full."""
    sections = list(dict.fromkeys(b["section_title"] for b in pool.blocks.values()))
    return dict(
        sections_seen=sections, objects_read=list(pool.opened), recent=sorted(fresh),
        searches=guard.searches, actions=guard.steps, prior_stalls=guard.stalls,
        review=("先检查本轮新增证据。若关键缺口仍无改善、没有具体新线索，主动 stop 并说明证据边界；"
                "若条件已足以推导则给出依据，不要求作者逐字写出结论。"
                if guard.searches and guard.steps >= 2 else
                "只补齐用户明确要求的事实，先核对已有材料。有直接线索时继续核查。"))


def _view(pool, previous, fresh, guard, feedback, titles):
    payload = pool.current["payload"]
    limits = guard.limits
    progress = [p.model_dump() for p in previous.points] if previous else []
    keep = set(_refs(previous))
    evidence, sources, objects, images = [], {}, [], {}
    related = {e for v in pool.seed["original"]["payload"]["visuals"] if v["id"] in pool.opened
               for e in v["linked"]}
    related.update(e for v in pool.current["original"]["payload"]["visuals"] if v["id"] in fresh
                   for e in v["linked"])
    for e in payload["evidence"]:
        eid = e["id"]
        lines = []
        for uid, (key,lo,hi) in pool.current["offsets"].items():
            if key == eid and (len(pool.blocks)<=3 or key in fresh or key in related or uid in keep):
                sources[uid] = pool.blocks[key]["content"][lo:hi]
                lines.append(f"[{uid}] "+sources[uid])
        if lines:
            evidence.append(dict(e, text="\n".join(lines)))
    for vid, item in pool.opened.items():
        obj = item["material"]
        sources[vid] = obj["label"]+"\n"+obj["content"]
        if vid in fresh:
            images[vid] = item["jpeg"]
            objects.append(obj)
        else:
            # Only prior extractions and referenced rows travel forward, not old bitmap data.
            old = {k:obj[k] for k in ("id","doc","kind","number","page")}
            if vid in keep and obj["kind"] == "table":
                old["content"] = obj["content"]
            objects.append(old)
    remaining = dict(steps=limits.max_steps-guard.steps,searches=limits.max_searches-guard.searches,
                     visuals=limits.max_visuals-guard.visuals,stalls=limits.max_stalls-guard.stalls)
    msg = dict(payload, evidence=evidence,progress=progress,history=pool.history,read_objects=objects,
               remaining=remaining,previous_error=feedback)
    if titles:
        linked = {pool.handles[v["id"]][1] for v in payload["visuals"]}
        linked.update(pool.handles[t][1] for t in pool.opened)
        msg["visuals"] = [dict(v,**titles.get(pool.handles[v["id"]][1],{}))
                          for v in payload["visuals"]]
        msg["visuals"].sort(key=lambda v:(-len(v.get("hits",[])),-len(v.get("caption_hits",[]))))
        msg["section_index"] = [title for key,title in titles.items() if key not in linked][:24]
    if previous:
        msg["coverage"] = _coverage(pool,guard,fresh)
        msg["reference"] = previous.reference.model_dump()
        if previous.reference.status != "not_needed":
            matches = [v for v in msg["visuals"] if v.get("measurements") and v["kind"]=="table"
                       and len(v.get("hits",[]))>=2]
            if matches and guard.searches and remaining["visuals"]:
                # Present the best matching measurement tables before looser
                # mentions (e.g. configuration lists without measurements).
                msg["visuals"] = matches[:4]
                msg.pop("section_index",None)
                msg["candidates"] = [c for c in msg["candidates"] if c.get("hits")]
            direct = [v["id"] for v in matches if "baseline" in v.get("caption_hits",[])]
            opened = [t for t in pool.opened if pool.opened[t]["material"]["kind"]=="table"]
            msg["audit"] = {
                "task": "对照的含义以结果表对该指标的正式定义为准。核对原图局限后独立求论文中的准确差值，不能要求图里必须画出对照。不要把多次尝试的派生指标当成一次运行的基线。",
                "results_with_baseline_in_caption": direct, "tables_already_read":opened,
                "next": ("有含基线表注的实验数据表，优先 read_visual 核实该表。"
                         if direct and remaining["visuals"] else
                         "检查已读实验表的定义和目标行。如果最优数据仍缺，请核对补充实验因素的表。"
                         if opened else "先找到对照数值的原始实验表，若现有表无对照信息则重检。")}
            msg["user_request"] = msg["question"]
            if opened and remaining["visuals"]:
                factors = _unverified_factors(msg,sources)
                if factors:
                    msg["audit"].update(unverified_factors=factors,
                        next="原文的最优范围还涉及其他实验因素。请先 read_visual 核实 unverified_factors 中未查看的对应结果表，核对原文相同任务、同一列组，再取跨因素最优值。当前单表最大值不能代表全部设置。")
    return deepcopy(msg),images,sources


def _command(d):
    # The original single-tool validator expects a text-only missing need. Its
    # execution request has no claims: visual and textual findings were checked
    # separately against the planner's actual visible sources.
    p = next(p for p in d.points if p.state not in ("supported", "derived"))
    return dict(points=[dict(need=p.need,scope="na",state="missing",finding=p.need,refs=[])],
                sufficient=False,action=d.action,targets=d.targets,query=d.query,keywords=d.keywords,why=d.why)


def _operation(db, pool, d, index, guard):
    command = _command(d)
    tools._proposal(pool,db,command,d.action)
    info = {}
    if d.action == "search_evidence":
        scope = tuple(sorted(str((doc,*pin)) for doc,pin in pool.versions.items()))
        keys = (*scope,str(pool.current["payload"]["section_limit"]),*d.targets)
        try:
            vector = index.query_vector(d.query)
        except Exception:
            vector = None  # exact comparison and BM25 remain available
        info = dict(query=d.query, gap=" ".join(sorted(
                        p.id for p in d.points if p.state not in ("supported", "derived"))),
                    vector=vector)
    else:
        idx = 2 if d.action=="read_parent" else 1
        keys = tuple(str((pool.handles[t][0],pool.handles[t][idx])) for t in d.targets)
    problem = guard.check(d.action,keys,**info)
    if problem:
        raise ValueError(problem)
    return command,keys,info


def _execute(db, pool, index, uploads, command, guard, titles):
    action = command["action"]
    if action=="read_visual":
        return tools.read_visual(pool,db,command,uploads),{}
    if action!="search_evidence":
        return pool.execute(db,command),{}
    n = guard.limits.search_limit
    options,stats = tools.research(pool,db,index,command,limit=n)
    counts = Counter(b["doc_id"] for b in pool.blocks.values())
    hits = []
    for hit in options["combined"]:
        if counts[hit["document_id"]] < pool.max_children:
            hits.append(hit)
            counts[hit["document_id"]] += 1
    step = tools.merge_hits(pool,db,command,hits,limit=n)
    anchors = _table_lane(db,pool,titles)
    discovered = _discover(db,pool,anchors+options["combined"])
    if step.get("no_progress"):
        pool.history.append(dict(step["event"],query=command["query"]))
    return step,dict({k:stats[k] for k in ("elapsed_ms","reranked","mmr","unique","shared")},
                     discovered=discovered)


def _dispatch(db, pool, d, index, uploads, guard, titles):
    """One model proposal may authorize several independent, budgeted reads."""
    if d.action != "read_visual":
        command, keys, info = _operation(db,pool,d,index,guard)
        result, stats = _execute(db,pool,index,uploads,command,guard,titles)
        guard.record(d.action,keys,**info)
        return dict(event=result["event"], stats=stats, operation_keys=list(keys))

    available = min(3, guard.limits.max_steps-guard.steps, guard.limits.max_visuals-guard.visuals)
    if not 1 <= len(d.targets) <= available:
        raise ValueError(f"choose_1_to_{available}_visible_objects" if available else "visual_budget")
    # Preflight the entire batch. No unseen item, duplicate alias or over-budget
    # request may partially mutate the pool before validation has completed.
    plans = [_operation(db,pool,d.model_copy(update={"targets":[vid]}),index,guard)
             for vid in d.targets]
    if len({keys[0] for _,keys,_ in plans}) != len(plans):
        raise ValueError("duplicate_target")
    operations, added, stats = [], [], {}
    for command,keys,info in plans:
        try:
            result, _ = _execute(db,pool,index,uploads,command,guard,titles)
        except ValueError as exc:
            if not operations:
                raise
            # Do not lose (or bill again for) an earlier successful read.
            stats["interrupted"] = dict(targets=command["targets"],error=str(exc))
            break
        guard.record(d.action,keys,**info)
        operations.append(dict(targets=command["targets"],operation_keys=list(keys)))
        added.extend(result["event"]["added"])
    return dict(event=dict(action=d.action,targets=[op["targets"][0] for op in operations],added=added),
                operations=operations, operation_keys=[op["operation_keys"][0] for op in operations],
                stats=stats)


def _new_items(pool, ids):
    evidence = []
    for tag in ids:
        if tag in pool.opened:
            item = pool.opened[tag]
            evidence.append(dict(item["material"],rects=item["source"]["rects"],
                                 sha256=sha256(item["jpeg"]).hexdigest()))
        else:
            b = pool.blocks[tag]
            evidence.append(dict(id=tag,section=b["section_title"],page=b["page_start"]+1,
                                 end_page=b["page_end"]+1,content=b["content"]))
    return evidence


def _gain(previous, current, fresh, leads):
    if not fresh and not leads:
        return False
    before = {p.id:p for p in previous.points}
    ranks = {"missing":0,"conflict":0,"partial":1,"supported":2,"derived":2}
    for p in current.points:
        old = before.get(p.id)
        cited = any(r.split(".")[0] in fresh for r in p.refs)
        if cited and (not old or ranks[p.state]>ranks[old.state]
                      or p.state=="conflict" and old.state!="conflict"):
            return True
    if current.reference.status=="identified" and previous.reference.status!="identified":
        return True
    # A newly found object/neighbor used for the next action is a concrete lead.
    return bool(leads.intersection(current.targets))


def _locations(pool, db, d):
    return {ref:pool.locate(db,ref) for ref in _refs(d)}


def _check_turn(d, previous, sources, view):
    errors = verify(d,previous,sources)
    if d.action == "stop" and not any(p.state == "conflict" for p in d.points):
        remaining = view.get("remaining", {})
        if (not view.get("coverage", {}).get("searches") and remaining.get("steps")
                and remaining.get("searches")):
            errors.append("search_for_missing_fact_before_stopping")
    if d.action == "read_visual" and set(d.targets) - {v["id"] for v in view["visuals"]}:
        errors.append("choose_a_visible_visual")
    if d.action == "read_candidates" and set(d.targets) - {v["id"] for v in view["candidates"]}:
        errors.append("choose_visible_candidates")
    if d.sufficient:
        if view.get("audit",{}).get("unverified_factors"):
            errors.append("check_unverified_factors_before_claiming_optimum")
        # The answer must actually ground a quantitative comparison, not just
        # mention a baseline next to an unrelated result from the same paper.
        if (d.reference.status=="identified" and not d.difference
                and re.search(r"差距|相差多少|差值|百分点|\bgap\b",view["question"],re.I)
                and not re.search(r"大约|估[算读]|约为|approx", view["question"],re.I)):
            errors.append("supply_verified_numeric_difference")
    return errors


def _feedback(step, d, sources):
    message = dict(action=step["action"],targets=step["targets"],errors=step["errors"])
    # A live search returns child handles (E5) and citable spans (E5.1, E5.2).
    # Identify the offending handles and show the valid range, never auto-pick
    # a span or silently treat the entire child as evidence for a claim.
    if d and any(err.startswith("check_refs_") for err in step["errors"]):
        invalid = {p.id: p.refs for p in d.points if "check_refs_"+p.id in step["errors"]}
        message["rejected_refs"] = invalid
        message["citable_ids"] = list(sources)
        message["repair_refs"] = (
            "重新核对 rejected_refs。E 整块不能引用，必须从 evidence 中选择有原文依据的具体段号，如 E5.2。"
            "只能引用 citable_ids 中的编号，未打开的 V 只能用于 targets。每项引用去重。"
            "没有可引用原文的事实设 missing，refs=[]，先查证，再给结论。")
    if d and d.action=="search_evidence" and len(d.targets)>1:
        message["search_scope"] = "一次只选一个优先章节 S，或用空数组在允许范围内检索。"
    if d and "inconsistent_stop" in step["errors"]:
        message["unresolved"] = [p.id for p in d.points if p.state not in ("supported","derived")]
        message["repair"] = ("逐项复核上述缺口。若仅缺用户没问的细节，按实际问题标为 supported；"
                             "可严格推出用 derived，列前提和引用。否则继续找证据或按缺证、冲突 stop。"
                             "只有所有必要项都已支持时才可 finish。")
    return message


def run_loop(db, seed, index, uploads, client, model, *, on_step=None, limits=Limits()):
    start = perf_counter()
    pool = EvidencePool(db,seed,max_children=limits.max_children)
    guard = Guard(limits)
    fresh, leads = set(pool.blocks), set()
    previous, feedback, titles = None, [], {}
    pending = False
    trace, usage = [], Counter()
    status = None
    while not status:
        pool._check_versions(db)
        view,images,sources = _view(pool,previous,fresh,guard,feedback,titles)
        since = perf_counter()
        d, errors, tokens, raw = ask(client,model,view,images)
        seconds = perf_counter()-since
        pool._check_versions(db)
        usage.update({k:tokens.get(k) or 0 for k in ("prompt_tokens","completion_tokens","total_tokens")})
        step = dict(round=len(trace), action=d.action if d else "invalid", targets=d.targets if d else [],
                    why=d.why if d else "", usage=tokens, model_seconds=seconds,tool_seconds=0,
                    request=view, images=list(images),raw=raw,decision=d.model_dump() if d else None,
                    errors=errors, obtained=[])
        if d:
            errors.extend(_check_turn(d,previous,sources,view))
        if not errors and pending:
            step["gain"] = _gain(previous,d,fresh,leads)
            guard.observe(step["gain"])
            pending = False
        if not errors and d.action=="finish":
            _locations(pool,db,d)
            previous,status = d,"sufficient"
        elif not errors and (d.action=="stop" or guard.terminal()):
            previous,status = d,guard.terminal() or "exhausted"
        elif not errors:
            since = perf_counter()
            try:
                known = set(pool.handles)
                dispatched = _dispatch(db,pool,d,index,uploads,guard,titles)
            except ValueError as exc:
                errors.append(str(exc))
            else:
                previous,pending = d,True
                if d.action in ("read_visual","search_evidence") and not titles and not seed["payload"]["section_limit"]:
                    titles = _titles(db,pool)
                if titles:
                    _object_hints(db,pool,titles)
                added = dispatched["event"]["added"]
                fresh = set(added)
                leads = (set(pool.handles)-known) | fresh
                step.update(**dispatched, obtained=_new_items(pool,added))
            step["tool_seconds"] = perf_counter()-since
        if errors:
            guard.reject()
            status = guard.terminal()
            # An invalid proposal cannot replace the last validated state.
            feedback = _feedback(step,d,sources)
        else:
            feedback = []
        if status and status!="sufficient" and previous and any(p.state=="conflict" for p in previous.points):
            status="conflict"
        step.update(status=status,executed=guard.steps,stalls=guard.stalls,invalid=guard.invalid)
        if status:
            if not errors and d.action in ("finish", "stop"):
                step["termination"] = d.action
            elif guard.invalid >= limits.max_invalid:
                step["termination"] = "invalid"
            elif guard.stalls >= limits.max_stalls:
                step["termination"] = "stalled"
            else:
                step["termination"] = "limit"
        trace.append(step)
        if on_step:
            on_step(step)

    citations = _locations(pool,db,previous)
    notice = ""
    if trace[-1]["termination"]=="stop":
        notice = previous.answer.strip() or (
            "现有证据存在冲突，无法确定唯一结论。" if status=="conflict" else
            "在已核查的材料中没有找到足够依据。")
    return dict(question=seed["payload"]["question"],prompt=PROMPT,status=status,
                notice=notice,
                answer=previous.answer if status=="sufficient" else "",
                points=[p.model_dump() for p in previous.points] if previous else [],
                citations=citations, steps=trace, usage=dict(usage), tool_count=guard.steps,
                model_seconds=sum(s["model_seconds"] for s in trace),
                tool_seconds=sum(s["tool_seconds"] for s in trace), seconds=perf_counter()-start)
