"""T3-2B-1: request-local, version-pinned evidence, two read-only operations.

The caller supplies a scoped batch or its trusted frozen V4 preparation. Only
the V4 decision is model-generated. No DB handles or block IDs go on the wire.
"""
from collections import defaultdict
from copy import deepcopy
import json
from time import perf_counter

from hierarchy import read_block, resolve_span
from t3_assessment import prepare, preview, send_request
import t3_assessment_v2 as v2
import t3_assessment_v3 as v3
import t3_assessment_v4 as v4


PROMPT = v4.PROMPT + """
这是一次补读后的复核。history 仅说明操作和新增编号，不是证据。把新增和已有 evidence 一起核对用户原问题。
同一节的内容可能按阅读先后列出，按文献、章节和 position 恢复顺序。指出各项已有的具体答案，数值要对应对象与条件。
若必要项均已得到原文支持，立即结束，不要为补充额外信息继续查找。不要重复已完成的操作。若仍缺证，按原规则建议下一步，不执行。
每个状态 supported 的要点只列直接支持它的原文分段，跨分段时同时引用。必须有 why。结束时也必须完整输出 JSON：
{"points":[{"need":"所问内容","scope":"matched","state":"supported","finding":"原文支持的具体结论","refs":["E3.1"]}],"sufficient":true,"action":"finish","targets":[],"query":"","keywords":[],"why":"简短说明"}"""


def subtract(start, end, covered):
    """Difference of half-open Unicode source intervals. Never join across a gap."""
    cursor = start
    for lo, hi in sorted(covered):
        if hi <= cursor:
            continue
        if lo >= end:
            break
        if cursor < lo:
            yield cursor, lo
        cursor = max(cursor, hi)
    if cursor < end:
        yield cursor, end


def _family(db, b):
    # Keep only short hints in memory until an adjacent child is selected.
    return [dict(id=key, section=b["section_title"], preview=" ".join(text.split())+"…")
            for key, text in db.execute("""
                SELECT id,substr(content,1,min(120,length(content)/2)) FROM reading_blocks
                WHERE generation=? AND section_id=? AND parent_block_id=?
                ORDER BY position,start_char,id""",
                (b["generation"], b["section_id"], b["parent_block_id"]))]


def _key(b):
    return (b["doc_id"], b["version_id"], b["generation"], b["section_id"])


def _numbered(blocks):
    """Yield text and stable reference offsets into unmodified child strings.

    Full units retain their original IDs. Split units receive fresh suffixes so
    an ID already cited by the first assessment never silently changes meaning.
    """
    covered = defaultdict(list)
    offsets, rendered, intervals = {}, {}, {}
    duplicates = {}
    owner = {}
    for eid, b in blocks.items():
        key = _key(b)
        content, begin = b["content"], b["start_char"]
        signature = (key, content)
        if signature in owner:
            duplicates[eid] = owner[signature]
            # Retain the second location, but send the identical text only once.
            covered[key].append((begin, b["end_char"]))
            continue
        owner[signature] = eid
        units = list(v2.units(content))
        extra = len(units)
        lines, parts = [], []
        for i, (start, end) in enumerate(units, 1):
            for a, z in subtract(begin+start, begin+end, covered[key]):
                lo, hi = a-begin, z-begin
                if not content[lo:hi].strip():
                    continue
                if (lo, hi) != (start, end):
                    extra += 1
                    uid = f"{eid}.{extra}"
                else:
                    uid = f"{eid}.{i}"
                offsets[uid] = [eid, lo, hi]
                parts.append((lo, hi))
                lines.append(f"[{uid}] " + content[lo:hi])
        if lines:
            rendered[eid] = "\n".join(lines)
            intervals[eid] = parts
        covered[key].append((begin, b["end_char"]))
    return rendered, offsets, intervals, duplicates


class EvidencePool:
    """One question only. Holds complete immutable children and a separate model view."""
    def __init__(self, db, prepared, *, max_children=16):
        self.seed = deepcopy(prepared)
        orig = self.seed["original"]
        self.handles = deepcopy(orig["handles"])
        self.scope = {tuple(self.handles[s["id"]]) for s in orig["payload"]["outline"]}
        self.docs = {}
        self.versions = {}
        self.blocks = {}
        self.opened = {}
        self.visual_anchors = {}
        self.history = []
        self.max_children = max_children
        self.archive = deepcopy(self.seed["offsets"])
        self.current = self.seed
        for item in orig["payload"]["evidence"] + orig["payload"]["candidates"]:
            doc, key, parent = self.handles[item["id"]]
            if self.docs.setdefault(doc, item["doc"]) != item["doc"]:
                raise ValueError("Inconsistent document alias")
            if item["id"].startswith("E"):
                block = read_block(db, doc, key)
                if item["text"] != block["content"] or item["section"] != block["section_title"]:
                    raise ValueError("Frozen evidence does not match index")
                self.blocks[item["id"]] = block
                self.versions[doc] = (block["generation"], block["version_id"])
            elif doc not in self.versions:
                row = db.execute("SELECT generation,version_id FROM active_indexes WHERE doc_id=?",
                                 (doc,)).fetchone()
                if not row:
                    raise LookupError("No active version for candidate")
                self.versions[doc] = tuple(row)
        for eid, b in self.blocks.items():
            self._verify(b, self.handles[eid][2])
        self._check_versions(db)

    @classmethod
    def from_batch(cls, db, question, batch, headings, section=None, **kwargs):
        payload, handles = prepare(question, batch, headings, section)
        families = {}
        for hit in batch.first:
            b = read_block(db, hit["document_id"], hit["child_id"])
            families[(b["doc_id"], b["parent_block_id"])] = _family(db,b)
        prepared = v4.upgrade(v3.upgrade(v2.upgrade(dict(payload=payload, handles=handles), families)))
        return cls(db, prepared, **kwargs)

    def _check_versions(self, db):
        for doc, expected in self.versions.items():
            row = db.execute("SELECT generation,version_id FROM active_indexes WHERE doc_id=?",
                             (doc,)).fetchone()
            if not row or tuple(row) != expected:
                raise LookupError("Document changed during assessment")

    def _verify(self, b, parent):
        doc = b["doc_id"]
        if (not parent or b["parent_block_id"] != parent
                or (b["generation"], b["version_id"]) != self.versions[doc]
                or (doc,b["section_id"]) not in self.scope
                or len(b["content"]) != b["end_char"]-b["start_char"]):
            raise ValueError("Invalid scope or source range")

    def _read_candidates(self, db, targets):
        for target in targets:
            doc, child, parent = self.handles[target]
            b = read_block(db, doc, child)
            self._verify(b, parent)
            yield b

    def _read_parent(self, db, targets):
        for target in targets:
            doc, child, parent = self.handles[target]
            members = _family(db, self.blocks[target])
            if child not in {x["id"] for x in members}:
                raise LookupError("Anchor is no longer a member of the parent")
            for item in members:
                b = read_block(db, doc, item["id"])
                self._verify(b, parent)
                yield b

    def execute(self, db, decision):
        """Only dispatch validated, allow-listed actions. No implicit follow-up."""
        started = perf_counter()
        self._check_versions(db)
        d, errors = v4.validate_text(json.dumps(decision, ensure_ascii=False), self.current)
        readers = {"read_candidates": self._read_candidates, "read_parent": self._read_parent}
        if errors or d["action"] not in readers:
            raise ValueError(f"Invalid or unsupported proposal: {errors}")
        selected = list(readers[d["action"]](db, d["targets"]))
        return self._merge(db, d, selected, started)

    def _merge(self, db, d, selected, started, *, reserve=()):
        blocks = dict(self.blocks)
        seen = {b["id"] for b in blocks.values()}
        additions = []
        for b in selected:
            if b["id"] in seen:
                continue
            seen.add(b["id"])
            eid = f"E{len(blocks)+1}"
            additions.append(eid)
            blocks[eid] = b
        if not additions:
            raise ValueError("No unread child in this operation")
        sizes = defaultdict(int)
        for b in blocks.values():
            sizes[b["doc_id"]] += 1
        if max(sizes.values()) > self.max_children:
            raise ValueError("Per-document evidence budget exceeded")
        event = dict(action=d["action"], targets=d["targets"], added=additions)
        if d["action"] == "search_evidence":
            event.update(query=d["query"], keywords=d["keywords"])
        original, families = self._materialize(db, blocks)
        if reserve:
            self._append_candidates(original, reserve)
        expanded = v4.upgrade(v3.upgrade(v2.upgrade(original, families)))
        expanded["payload"]["history"] = self.history + [event]
        merged = self._view(expanded, blocks)
        if self.opened:
            self._visual_view(merged)
        self._check_versions(db)
        for uid, loc in merged["offsets"].items():
            if uid in self.archive and self.archive[uid] != loc:
                raise ValueError("Existing citation was renumbered")
        self.archive.update(merged["offsets"])
        self.blocks = blocks
        self.handles = original["handles"]
        self.history.append(event)
        self.current = merged
        return dict(event=event, selected_ids=[b["id"] for b in selected],
                    before=expanded, after=merged, seconds=perf_counter()-started)

    def _materialize(self, db, blocks):
        original = deepcopy(self.current["original"])
        payload, handles = original["payload"], original["handles"]
        seen = {b["id"] for b in blocks.values()}
        payload["candidates"] = [c for c in payload["candidates"] if handles[c["id"]][1] not in seen]
        payload["evidence"] = []
        objects = {handles[v["id"]][1]:v for v in payload["visuals"]}
        has_visuals = db.execute("SELECT 1 FROM sqlite_master WHERE name='block_visual_links'").fetchone()
        families = {}
        for eid, b in blocks.items():
            doc, key, parent = b["doc_id"], b["id"], b["parent_block_id"]
            handles[eid] = [doc, key, parent]
            if (doc,parent) not in families:
                families[(doc,parent)] = _family(db, b)
            page = b["page_start"]
            payload["evidence"].append(dict(id=eid, doc=self.docs[doc], section=b["section_title"],
                                            position=b["start_char"], page=page+1 if page is not None else None,
                                            text=b["content"]))
            if not has_visuals:
                continue
            for oid, kind, number, index in db.execute("""
                    SELECT DISTINCT v.id,v.kind,v.number,v.page_index
                    FROM block_visual_links l JOIN visual_objects v ON v.id=l.object_id
                    WHERE l.block_id=? AND v.generation=? ORDER BY v.page_index, v.id""",
                    (key,b["generation"])):
                if oid not in objects:
                    vid = f"V{len(objects)+1}"
                    handles[vid] = [doc,oid]
                    objects[oid] = dict(id=vid,kind=kind,number=number,page=index+1,linked=[])
                if eid not in objects[oid]["linked"]:
                    objects[oid]["linked"].append(eid)
        payload["visuals"] = list(objects.values())
        return original, families

    def _append_candidates(self, original, reserve):
        payload, handles = original["payload"], original["handles"]
        known = {v[1] for k,v in handles.items() if k.startswith(("E","C"))}
        number = max((int(k[1:]) for k in handles if k.startswith("C")), default=0)
        for b, keywords in reserve:
            if b["id"] in known:
                continue
            number += 1
            tag = f"C{number}"
            doc = b["doc_id"]
            handles[tag] = [doc,b["id"],b["parent_block_id"]]
            payload["candidates"].append(dict(id=tag,doc=self.docs[doc],section=b["section_title"],
                page=None if b["page_start"] is None else b["page_start"]+1,
                preview=preview(b["content"],keywords), ranks={}))
            known.add(b["id"])

    def _visual_view(self, prepared):
        payload = prepared["payload"]
        payload["visuals"] = [v for v in payload["visuals"] if v["id"] not in self.opened]
        payload["read_objects"] = [v["material"] for v in self.opened.values()]

    def _commit_visual(self, db, item):
        self._check_versions(db)
        vid = item["material"]["id"]
        if vid in self.opened:
            raise ValueError("Visual object already read")
        self.opened[vid] = item
        event = dict(action="read_visual", targets=[vid], added=[vid])
        self.history.append(event)
        self.current = deepcopy(self.current)
        self._visual_view(self.current)
        self.current["payload"]["history"] = deepcopy(self.history)
        return event

    @staticmethod
    def _view(expanded, blocks):
        result = deepcopy(expanded)
        payload = result["payload"]
        text, offsets, intervals, duplicates = _numbered(blocks)
        result.update(offsets=offsets, intervals=intervals, duplicates=duplicates)
        payload["evidence"] = [dict(e, text=text[e["id"]]) for e in payload["evidence"] if e["id"] in text]
        payload["parent_hints"] = {k:v for k,v in payload["parent_hints"].items() if k in text}
        for v in payload["visuals"]:
            v["linked"] = list(dict.fromkeys(duplicates.get(e,e) for e in v["linked"]
                                             if e in text or e in duplicates))
        payload["visuals"] = [v for v in payload["visuals"] if v["linked"] or v.get("via_search")]
        for event in payload["history"]:
            if event["action"] != "read_visual":
                event["added"] = [eid for eid in event["added"] if eid in text]
        return result

    def locate(self, db, uid):
        """Resolve an evidence ID to the actual PDF page(s), not the child's first page."""
        self._check_versions(db)
        if uid in self.opened:
            return [deepcopy(self.opened[uid]["source"])]
        eid, lo, hi = self.archive[uid]
        block = self.blocks[eid]
        spans = resolve_span(db, block["doc_id"], block["id"], lo, hi)
        for span in spans:
            if span["excerpt"] != block["content"][span["block_start"]:span["block_end"]]:
                raise ValueError("Citation text differs from source")
        return spans

    def supplement_once(self, db, decision, client, model):
        """Exactly one expansion and one assessment. A new suggested action is never run."""
        step = self.execute(db, decision)
        review = assess(client, model, step["after"])
        self._check_versions(db)
        suggestion = None if review["errors"] else review["decision"]
        refs = dict.fromkeys(uid for point in (suggestion or {}).get("points", [])
                             for uid in point["refs"])
        return dict(event=step["event"], suggestion=suggestion,
                    citations={uid:self.locate(db, uid) for uid in refs},
                    usage=review["usage"], errors=review["errors"])


def assess(client, model, prepared):
    """One post-read decision, strictly no additional retrieval."""
    response = send_request(client, model, prepared["payload"], PROMPT,
                            lambda raw,_: v4.validate_text(raw, prepared))
    response["raw_errors"] = response["errors"]
    if response["finish_reason"] == "stop":
        response.update(v4.resolve(response["raw"], prepared))
    return response
