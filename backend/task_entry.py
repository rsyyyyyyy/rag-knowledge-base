"""Experimental task classification, scope validation and deterministic catalog answers."""
from collections import Counter
import json
from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from knowledge_search import default_folder_id
from llm import thinking_options
from search_text import normalized

SKILL = Path(__file__).resolve().parents[1] / ".agents/skills/literature-qa"
GENERAL = (
    "你是专业的个人学术文献助手，也可以回答通用问题。默认使用用户提问的语言。"
    "保留用户原始问题的要求，补全问题仅帮助理解指代。按需要使用 Markdown、表格或公式，"
    "明确不确定性。本轮未读取论文正文，禁止声称已查阅文献或编造引用。"
)
META = {"title": "标题", "authors": "作者", "year": "发表年份", "venue": "期刊或会议",
        "doi": "DOI", "abstract": "摘要"}
FIELDS = set(META) | {"library_overview", "folder_list", "document_list", "document_count",
                      "document_status", "sections", "metadata", "paper_card"}
FACETS = {"research_question": "研究问题", "methodology": "研究方法", "findings": "研究发现",
          "conditions": "适用条件", "limitations": "研究局限"}
STATUS = {"queued": "排队中", "processing": "解析中", "failed": "解析失败",
          "parsed": "已解析", "succeeded": "已解析", "ready": "已解析", "pending": "等待解析"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Target(Strict):
    document_ids: list[str]
    folder_ids: list[str]


class SearchQuery(Strict):
    document_id: str | None
    query: str = Field(min_length=1, max_length=500, pattern="[a-zA-Z]")
    keywords: list[str] = Field(min_length=1, max_length=6)
    section: str | None = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode="after")
    def check_keywords(self):
        if any(not word or len(word) > 160 for word in self.keywords):
            raise ValueError("Invalid search keywords")
        return self


class Classification(Strict):
    type: Literal["T0", "T1", "T2", "T3"]
    question: str = Field(min_length=1, max_length=8000)
    status: Literal["ready", "clarification_required", "document_not_found"]
    message: str | None = None
    target: Target | None = None
    fields: list[str] = Field(default_factory=list)
    filters: dict[str, str | int] = Field(default_factory=dict)
    action: str | None = None
    reading_range: dict | None = None
    coverage: str | None = None
    queries: list[SearchQuery] | None = None
    diversify_documents: bool = False

    @model_validator(mode="after")
    def check(self):
        keys = self.model_fields_set - {"type", "status", "question"}
        if self.status != "ready":
            if keys != {"message"} or not self.message:
                raise ValueError("Invalid clarification")
            return self
        if self.type == "T0":
            if keys:
                raise ValueError("Unexpected general parameters")
            return self
        if not self.target:
            raise ValueError("Missing scope")
        if self.type == "T3":
            if (keys - {"diversify_documents"} != {"target", "coverage", "queries"}
                    or self.coverage not in ("global", "per_document") or not self.queries):
                raise ValueError("Invalid T3 parameters")
            docs, folders = self.target.document_ids, self.target.folder_ids
            if ((docs and folders) or any(not k for k in docs + folders)
                    or len(set(docs + folders)) != len(docs + folders)):
                raise ValueError("Ambiguous retrieval scope")
            expected = docs if docs and (self.coverage == "per_document" or len(docs) == 1) else [None]
            if [q.document_id for q in self.queries] != expected:
                raise ValueError("Queries do not match the requested document scope")
            if self.diversify_documents and self.coverage != "global":
                raise ValueError("Document diversity only applies to global search")
        if self.type == "T2":
            if (keys != {"target", "action", "reading_range"}
                    or self.action not in {"summary", "introduction", "explain", "translate", "compare", "synthesis"}
                    or not self.reading_range or set(self.reading_range) != {"type", "value"}):
                raise ValueError("Invalid reading parameters")
            kind, value = self.reading_range["type"], self.reading_range["value"]
            if kind == "section":
                valid = isinstance(value, str) and 0 < len(value.strip()) <= 300
            elif kind == "page":
                valid = (isinstance(value, list) and len(value) == 2 and
                         all(type(x) is int for x in value) and 1 <= value[0] <= value[1])
            else:
                valid = kind in ("document", "abstract", "conclusion") and value is None
            if not valid or any(not x for x in self.target.document_ids + self.target.folder_ids):
                raise ValueError("Invalid reading range")
        if self.type == "T1":
            if keys != {"target", "fields", "filters"} or not self.fields or set(self.fields) - FIELDS:
                raise ValueError("Invalid catalog fields")
            for k, v in self.filters.items():
                if k == "year" and type(v) is int and 1000 <= v <= 9999:
                    continue
                if k not in {"authors", "title", "venue", "doi", "filename", "status"} or not isinstance(v, str) or not v.strip():
                    raise ValueError("Invalid filter")
        return self


@lru_cache(maxsize=1)
def prompt():
    return "\n\n".join((SKILL / p).read_text("utf8") for p in
                       ("SKILL.md", "references/planning.md", "references/workflows.md"))


def classify(client, model, question, history, snapshot):
    docs = snapshot["available_documents"]
    state = snapshot["working_state"]
    data = dict(question=question,
                history=[{"question": h["question"], "answer": h["answer"]} for h in history],
                working_state={key: [x["id"] for x in state.get(key, [])] for key in ("focus", "group")},
                catalog={"documents": docs, "folders": snapshot["folders"],
                         "complete": not snapshot["catalog_truncated"] and len(snapshot["folders"]) < 100})
    messages = [{"role": "system", "content": prompt()},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]

    def request_plan(messages):
        reply = client.chat.completions.create(
            model=model, messages=messages, response_format={"type": "json_object"},
            temperature=0, max_tokens=1800, extra_body=thinking_options(client, model))
        if not reply.choices:
            raise ValueError("Empty classification")
        return reply.choices[0].message.content or "", reply.usage.total_tokens if reply.usage else 0

    raw, tokens = request_plan(messages)
    try:
        return Classification.model_validate_json(raw), tokens
    except ValidationError as error:
        # A multi-part question can lead the model to propose several searches
        # for one paper. Allow one schema repair, never a change in paper scope.
        draft = json.loads(raw)
        if not isinstance(draft, dict) or draft.get("type") != "T3" or draft.get("status") != "ready":
            raise
        target = Target.model_validate(draft.get("target"))
        problems = [{"field": e["loc"], "error": e["msg"]} for e in error.errors()[:5]]
        feedback = ("请只修正 T3 格式，保留原问题中的所有子问题和原 target。单篇只给一条合并后的"
                    "英文 query，document_id 必须与目标一致，keywords 最多 6 个。仅当所有子问题都限定"
                    "在同一节时才填写 section。只返回完整 JSON。校验信息 " + json.dumps(problems))
        fixed, extra = request_plan(messages + [{"role": "assistant", "content": raw},
                                               {"role": "user", "content": feedback}])
        task = Classification.model_validate_json(fixed)
        if task.type != "T3" or task.status != "ready" or task.target != target:
            raise ValueError("Changed scope during T3 repair")
        return task, tokens + extra


def visible(service, scope):
    docs = service._documents(scope)
    folders = service.catalog.load("folders")
    default = default_folder_id(folders)
    if scope.folder_ids is not None:
        folders = [f for f in folders if f["id"] in scope.folder_ids]
    if scope.document_ids is not None:
        used = {d.get("folder_id") or default for d in docs.values()}
        folders = [f for f in folders if f["id"] in used]
    return docs, folders, default


def constrain_snapshot(snapshot, service, scope):
    _, folders, default = visible(service, scope)
    snapshot["folders"] = [{"id": f["id"], "name": f["name"], "parent_id": f.get("parent_id")}
                           for f in folders[:100]]
    for d in snapshot["available_documents"]:
        d["folder_id"] = d.get("folder_id") or default


def clean(value):
    if isinstance(value, list):
        value = "、".join(str(v) for v in value)
    return re.sub(r"([\\\x60*_\[\]<>|~])", r"\\\1", " ".join(str(value or "未记录").split()))


def link(doc, meta, label=None, page=0, profile=False):
    label = clean(label or meta["filename"])
    version = meta.get("version_id")
    if not version or not re.fullmatch(r"[\w-]+", doc):
        return label
    if not meta["filename"].lower().endswith(".pdf"):
        version = "text"
    if not re.fullmatch(r"[\w-]+", version):
        return label
    action = "profile" if profile else str(page)
    return f"[{label}](#library/{doc}/{version}/{action})"


def matches(meta, filters):
    missing = []
    for k, v in filters.items():
        actual = meta.get(k)
        if not actual:
            missing.append(META.get(k, k))
            continue
        values = actual if isinstance(actual, list) else [actual]
        options = [normalized(str(x)) for x in values]
        expected = normalized(str(v))
        if k == "status":
            options += [normalized(STATUS.get(str(actual), "")), "可检索" if meta["searchable"] else "不可检索"]
        if expected not in options:
            return False, []
    return not missing, missing


def render_card(doc, meta, result):
    artifact = result.get("artifact")
    if not artifact:
        state = result.get("state")
        label = {"queued": "卡片等待生成", "processing": "卡片生成中", "failed": "卡片生成失败",
                 "not_ready": "文献尚未完成索引"}.get(state, "尚未生成论文卡片")
        return label + (" · " + link(doc, meta, "查看或生成卡片", profile=True) if meta["searchable"] else "")
    notes = {n["id"]: n for n in artifact["notes"]}
    lines = []
    facets = FACETS
    if artifact.get("schema_version") == "paper-card-v2":
        from experimental_profiles import FIELDS
        facets = FIELDS
    for key, title in facets.items():
        selected = [notes[i] for i in artifact["fields"].get(key, []) if i in notes]
        lines.append(f"**{title}**")
        for note in selected:
            pages = dict.fromkeys((e["page_index"], e.get("section_heading")) for e in note.get("evidence", [])
                                  if e.get("page_index") is not None)
            refs = " ".join(link(doc, meta, (heading + " · " if heading else "") + f"第 {p+1} 页", p)
                            for p, heading in pages)
            lines.append("- " + clean(note["text"]) + " " + refs)
        if not selected:
            lines.append("未记录")
    return "\n\n".join(lines)


def render_catalog(task, service, profiles, scope, state):
    """Caller holds the index lock. Never widen an empty or stale selection."""
    docs, folders, default = visible(service, scope)
    target = task.target
    keys = list(dict.fromkeys(target.document_ids))
    folder_ids = set(target.folder_ids)
    names = {f["id"]: f["name"] for f in folders}
    if not set(keys) <= docs.keys() or not folder_ids <= names.keys():
        return "所选文献或文件夹已变化或不在当前范围，请重新指定。"
    if folder_ids:
        names = {k: n for k, n in names.items() if k in folder_ids}
    active = service._active(docs)
    statuses = service.store.status_snapshot()
    rows, unknown = {}, Counter()
    order = keys or sorted(docs, key=lambda k: (docs[k].get("uploaded_at") or "", k), reverse=True)
    for doc in order:
        m = dict(docs[doc])
        folder = m.get("folder_id") or default
        if folder_ids and folder not in folder_ids:
            if keys:
                return "所选文献与文件夹不匹配，请重新指定。"
            continue
        m.update(folder_id=folder, searchable=doc in active,
                 version_id=active.get(doc, (None, None))[1],
                 authors=m.get("authors") or m.get("author"),
                 status=statuses.get(doc, (None,)*4)[3] or ("parsed" if doc in active else m.get("status")))
        ok, missing = matches(m, task.filters)
        unknown.update(missing)
        if ok:
            rows[doc] = m
    fields = set(task.fields)
    if keys or task.filters:
        names = {k: n for k, n in names.items() if any(m["folder_id"] == k for m in rows.values())}
    lines = []
    def profile(doc):
        if doc not in active:
            return {"state": "not_ready"}
        return profiles.store.get(doc, profiles.config_key, active[doc][1])

    if "library_overview" in fields:
        cards = sum(bool(profile(doc).get("artifact")) for doc in rows)
        indexed = sum(m["searchable"] for m in rows.values())
        lines.append(f"当前范围共 **{len(rows)} 篇文献**，{len(names)} 个文件夹。"
                     f"可检索 {indexed} 篇，未就绪 {len(rows)-indexed} 篇，已生成卡片 {cards} 篇。")
    if fields & {"folder_list", "library_overview"}:
        counts = Counter(m["folder_id"] for m in rows.values())
        parents = {f["id"]: f.get("parent_id") for f in folders}
        def path(k):
            seen, parts = set(), []
            while k in names and k not in seen:
                seen.add(k)
                parts.append(clean(names[k]))
                k = parents.get(k)
            return " / ".join(reversed(parts))
        lines.append("\n".join(f"- {path(k)}（直接收录 {counts[k]} 篇）" for k in names) or "当前范围没有文件夹。")
    if fields & {"document_list", "document_count"} and "library_overview" not in fields:
        lines.append(f"当前范围符合条件的文献共 **{len(rows)} 篇**。")
    details = fields - {"library_overview", "folder_list", "document_count"}
    if details and not rows:
        lines.append("当前范围未找到符合条件的文献记录。")
    if "metadata" in fields:
        fields.update(META)
    for i, (doc, m) in enumerate(rows.items(), 1):
        if not details:
            break
        title = link(doc, m)
        entry = [f"{i}. {title}" if details == {"document_list"} else f"**{i}. {title}**"]
        if "document_list" in fields:
            entry[0] += " · " + " · ".join(clean(m[k]) for k in ("authors", "year") if m.get(k))
            entry[0] = entry[0].removesuffix(" · ")
        if "document_status" in fields:
            entry.append(f"{clean(names.get(m['folder_id']))} · "
                         f"{clean(STATUS.get(m['status'], m['status']))} · "
                         + ("可检索" if m["searchable"] else "暂不可检索"))
        entry.extend(f"{label}　{clean(m.get(key))}" for key, label in META.items() if key in fields)
        if "sections" in fields:
            info = service.session(scope).list_sections(doc, m["version_id"])
            outline = []
            for sec in (info or {}).get("sections", []):
                page = sec["page_start"]
                label = clean(sec["title"]) if page is None else link(doc, m, f"{sec['title']} · 第 {page+1} 页", page)
                outline.append("  " * max(0, sec["level"]-1) + "- " + label)
            entry.append("\n".join(outline) or "暂无已识别章节。")
        if "paper_card" in fields:
            entry.append(render_card(doc, m, profile(doc)))
        lines.append("\n\n".join(entry))
    if unknown:
        lines.append("未纳入筛选的缺失项：" + "，".join(f"{k}缺失 {n} 篇" for k,n in unknown.items()) + "。")
    if rows and details:
        refs = [dict(id=k, filename=m["filename"], version_id=m["version_id"]) for k,m in rows.items()]
        if "document_list" in fields:
            state.update(group=refs, focus=refs if len(refs)==1 else [])
        elif len(refs)==1 and not (fields == {"document_status"} and len(keys)>1):
            state["focus"] = refs
    return "\n\n".join(lines)
