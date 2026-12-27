"""Personal research notes. Saved evidence is a snapshot, independent of re-indexing."""
import json
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from research_references import CITATION, Provenance, cited_sources, prose


class NoteSource(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=256)
    filename: str = Field(min_length=1, max_length=1024)
    excerpt: str = Field(default="", max_length=50000)
    version_id: str | None = Field(None, max_length=256)
    document_version_id: str | None = Field(None, max_length=256)
    chunk_id: str | None = Field(None, max_length=512)
    evidence_id: str | None = Field(None, max_length=512)
    span_id: str | None = Field(None, max_length=512)
    section_id: str | None = Field(None, max_length=512)
    excerpt_start: int | None = Field(None, ge=0)
    excerpt_end: int | None = Field(None, ge=0)
    citation_number: int | None = Field(None, ge=1)
    page_index: int | None = Field(None, ge=0)
    rects: list[tuple[float, float, float, float]] | None = Field(None, max_length=2000)
    citation_precision: Literal["line", "fragment", "page", "quote", "text"] | None = None
    # Preserve the PDF overlay and its label when reopening a saved citation.
    preview_outline: bool | None = Field(None, strict=True)
    object_id: str | None = Field(None, max_length=512)
    object_kind: Literal["figure", "table", "formula"] | None = None
    object_label: str | None = Field(None, max_length=512)
    object_format: str | None = Field(None, max_length=64)
    page_check: Literal["continuous", "review_layout", "unavailable"] | None = None
    attachmentBasis: Literal["pdf", "abstract"] | None = None
    sourceUrl: str | None = Field(None, max_length=4096, pattern=r"^https?://")

    @field_validator("rects")
    @classmethod
    def check_rects(cls, value):
        if any(not (0 <= x <= x2 <= 1 and 0 <= y <= y2 <= 1)
               for x, y, x2, y2 in value or []):
            raise ValueError("标注超出页面边界")
        return value


class NoteDraft(Provenance):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=100000)
    kind: Literal["manual", "answer", "annotation", "visual", "compare", "review", "gaps", "writing"] = "manual"
    tags: list[str] = Field(default_factory=list, max_length=12)
    sources: list[NoteSource] = Field(default_factory=list, max_length=100)

    @field_validator("title", "body")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("标题或正文不能为空")
        return value.strip()

    @field_validator("tags")
    @classmethod
    def normalize(cls, tags):
        if any(len(tag.strip()) > 40 for tag in tags):
            raise ValueError("标签过长")
        return list(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))

    @field_validator("sources")
    @classmethod
    def unique_numbers(cls, sources):
        numbers = [s.citation_number for s in sources if s.citation_number is not None]
        if len(numbers) != len(set(numbers)):
            raise ValueError("同一篇笔记中引用编号不能重复")
        return sources


class NoteEdit(NoteDraft):
    revision: int = Field(ge=1)


class ResearchNotes:
    def __init__(self, catalog):
        self.catalog = catalog

    def initialize(self):
        with self.catalog.connect() as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS research_notes (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
                    kind TEXT NOT NULL, tags TEXT NOT NULL, sources TEXT NOT NULL,
                    filenames TEXT NOT NULL, updated_at TEXT NOT NULL, revision INTEGER NOT NULL,
                    provenance TEXT NOT NULL DEFAULT '{}'
                )
            """)
            if not any(r[1] == "provenance" for r in db.execute("PRAGMA table_info(research_notes)")):
                db.execute("ALTER TABLE research_notes ADD COLUMN provenance TEXT NOT NULL DEFAULT '{}'")

    def list(self, q, kind, offset, limit):
        filters = []
        params = []
        if q.strip():
            filters.append("instr(lower(title || char(10) || body || char(10) || tags || char(10) || filenames), lower(?)) > 0")
            params.append(q.strip())
        if kind:
            filters.append("kind = ?")
            params.append(kind)
        clause = " FROM research_notes" + (" WHERE " + " AND ".join(filters) if filters else "")
        with self.catalog.connect() as db:
            total = db.execute("SELECT COUNT(*)" + clause, params).fetchone()[0]
            rows = db.execute(
                "SELECT id, title, substr(body, 1, 180), kind, tags, updated_at, revision" +
                clause + " ORDER BY updated_at DESC, id LIMIT ? OFFSET ?", [*params, limit, offset],
            ).fetchall()
        return {"total": total, "notes": [
            dict(id=i, title=title, preview=preview, kind=k, tags=json.loads(tags), updated_at=ts, revision=rev)
            for i, title, preview, k, tags, ts, rev in rows
        ]}

    def get(self, note_id):
        with self.catalog.connect() as db:
            row = db.execute(
                "SELECT title, body, kind, tags, sources, updated_at, revision, provenance FROM research_notes WHERE id=?",
                (note_id,),
            ).fetchone()
        if not row:
            raise HTTPException(404, "笔记不存在或已删除")
        title, body, kind, tags, sources, ts, rev, encoded = row
        history = Provenance.model_validate_json(encoded)
        available = [NoteSource.model_validate(s) for s in json.loads(sources)]
        try:
            visible = cited_sources(body, available, keep_attachments=True)
            origin = history.snapshot(kind=kind, cited=any(s.citation_number for s in visible))
            if encoded == "{}" and len(visible) != len(available):
                # Preserve pre-upgrade snapshots, but never link an ambiguous legacy [n].
                origin.warnings.append("旧笔记中部分原文未明确绑定正文。请核对并补充链接，保存后将移除未绑定编号。")
                visible = available
        except HTTPException as exc:
            # Old broken notes must remain editable. Never silently change the saved text.
            visible = available
            origin = history.snapshot(kind=kind)
            origin.warnings.append(exc.detail)
        return dict(id=note_id, title=title, body=body, kind=kind, tags=json.loads(tags),
                    sources=[s.model_dump(mode="json", exclude_none=True) for s in visible],
                    updated_at=ts, revision=rev, **origin.model_dump())

    def save(self, draft: NoteDraft, note_id=None):
        # A legacy chat answer may have one archived, version-pinned PDF
        # but no citation_number. Only the explicit [1] anchor is unambiguous.
        available = draft.sources
        legacy = (draft.kind == "answer" and len(available) == 1
                  and available[0].citation_number is None and available[0].version_id
                  and available[0].version_id == available[0].document_version_id
                  and any(("1", "1") in CITATION.findall(line) for line in prose(draft.body)))
        if legacy:
            available = [available[0].model_copy(update={"citation_number": 1})]
        used = cited_sources(draft.body, available, keep_attachments=True)
        sources = [s.model_dump(mode="json", exclude_none=True) for s in used]
        origin = draft.snapshot(kind=draft.kind, cited=any(s.citation_number for s in used))
        if legacy:
            origin.warnings.append("此历史回答只有一个版本明确的来源，已关联到首条引用，请核实。")
        encoded = json.dumps(sources, ensure_ascii=False)
        if len(encoded) > 2_000_000:
            raise HTTPException(413, "笔记引用内容过多，请拆分保存")
        now = datetime.now(timezone.utc).isoformat()
        values = (draft.title, draft.body, draft.kind, json.dumps(draft.tags, ensure_ascii=False),
                  encoded, "\n".join(dict.fromkeys(s.filename for s in used)), now)
        with self.catalog.connect() as db, db:
            if note_id is None:
                note_id, revision = uuid4().hex, 1
                db.execute("""
                    INSERT INTO research_notes(title, body, kind, tags, sources, filenames, updated_at, provenance, id, revision)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (*values, origin.model_dump_json(), note_id, revision))
            else:
                old = db.execute("SELECT body, provenance FROM research_notes WHERE id=? AND revision=?",
                                 (note_id, draft.revision)).fetchone()
                if old:
                    # Do not let an older client discard warnings when submitting a body edit.
                    previous = Provenance.model_validate_json(old[1])
                    if previous.generation != "unknown":
                        origin.generation = previous.generation
                    origin.edited = origin.edited or previous.edited or old[0] != draft.body
                    origin.warnings = list(dict.fromkeys(previous.warnings + origin.warnings))
                    if len(origin.warnings) > 120:
                        raise HTTPException(422, "警告过多，请拆分笔记。")
                revision = draft.revision + 1
                changed = db.execute("""
                    UPDATE research_notes SET title=?, body=?, kind=?, tags=?, sources=?,
                        filenames=?, updated_at=?, provenance=?, revision=? WHERE id=? AND revision=?
                """, (*values, origin.model_dump_json(), revision, note_id, draft.revision))
                if not changed.rowcount:
                    raise HTTPException(409, "笔记已更新或删除，请复制本次修改后重新打开")
        return dict(id=note_id, revision=revision, updated_at=now, title=draft.title,
                    body=draft.body, kind=draft.kind, tags=draft.tags, sources=sources, **origin.model_dump())

    def delete(self, note_id, revision):
        with self.catalog.connect() as db, db:
            if not db.execute("DELETE FROM research_notes WHERE id=? AND revision=?",
                              (note_id, revision)).rowcount:
                raise HTTPException(409, "笔记已更新或删除，请刷新后重试")


def create_notes_router(notes):
    router = APIRouter(prefix="/api/research/notes", tags=["科研笔记"])

    @router.get("")
    def list_notes(q: str = Query("", max_length=200), kind: str = "", offset: int = Query(0, ge=0),
                   limit: int = Query(24, ge=1, le=100)):
        return notes.list(q, kind, offset, limit)

    @router.get("/{note_id}")
    def get_note(note_id: str):
        return notes.get(note_id)

    @router.post("", status_code=201)
    def add_note(draft: NoteDraft):
        return notes.save(draft)

    @router.put("/{note_id}")
    def update_note(note_id: str, draft: NoteEdit):
        return notes.save(draft, note_id)

    @router.delete("/{note_id}", status_code=204)
    def delete_note(note_id: str, revision: int = Query(ge=1)):
        notes.delete(note_id, revision)
        return Response(status_code=204)

    return router
