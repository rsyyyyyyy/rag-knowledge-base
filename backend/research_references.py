"""Keep note and export citations tied to the exact source snapshot."""
import re
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, StringConstraints


# A number in the paper's own bibliography is not an application citation.
# Likewise, URL fragments on another website never count as local evidence.
CITATION = re.compile(r"(?<![\\!])\[([1-9][0-9]{0,5})\]\(#evidence-([1-9][0-9]{0,5})\)")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})")
_INLINE = re.compile(r"(?<![\\\x60])(\x60+)(?!\x60).*?(?<!\x60)\1(?!\x60)")
_INVALID = re.compile(r"\]\(\s*<?#evidence-", re.I)


def prose(text):
    """Ignore examples in Markdown code and escaped copies of the link syntax."""
    fence = ""
    for line in text.splitlines():
        delim = _FENCE.match(line)
        if fence:
            if delim and delim[1].startswith(fence) and line.strip() == delim[1]:
                fence = ""
            continue
        if delim:
            fence = delim[1]
            continue
        line = _INLINE.sub(" ", line)
        yield re.sub(r"\\\[[^\]\n]*\]\(#evidence-[^)\n]*\)", " ", line)


def cited_sources(text, sources, *, keep_attachments=False):
    """Resolve explicit evidence numbers, never by ordering or filename."""
    numbered = [s.citation_number for s in sources if s.citation_number is not None]
    available = set(numbered)
    if len(available) != len(numbered):
        raise HTTPException(422, "原文引用编号重复。")
    selected = set()
    for line in prose(text):
        for label, target in CITATION.findall(line):
            if label != target or int(target) not in available:
                raise HTTPException(422, f"引用 [{label}] 无对应原文，请修正或删除该链接。")
            selected.add(int(target))
        if _INVALID.search(CITATION.sub("", line)):
            raise HTTPException(422, "引用链接不完整，请检查 #evidence- 附近的内容。")
    active = [s for s in sources if s.citation_number in selected
              or (keep_attachments and s.citation_number is None)]
    for source in active:
        if source.version_id and source.document_version_id and source.version_id != source.document_version_id:
            raise HTTPException(422, "同一条引用的原文版本不一致，请重新选择该片段。")
    return active


class Provenance(BaseModel):
    generation: Literal["unknown", "local", "hybrid", "model", "manual", "extract", "diagram", "experiment"] = "unknown"
    warnings: list[Annotated[str, StringConstraints(max_length=12000)]] = Field(default_factory=list, max_length=120)
    edited: bool = False
    verification: Literal["review_required", "source_linked_review_required"] = "review_required"

    def snapshot(self, *, kind=None, cited=False):
        generation = self.generation
        if kind == "manual" and generation == "unknown":
            generation = "manual"
        if kind == "annotation":
            generation = "extract"
        # Never promote a claim to verified based on a client-supplied flag.
        return Provenance(generation=generation, warnings=list(dict.fromkeys(self.warnings)), edited=self.edited,
                          verification="source_linked_review_required" if cited else "review_required")

    def description(self):
        label = {
            "local": "本地模板或导读", "model": "AI 生成", "hybrid": "混合来源",
            "manual": "用户提供", "extract": "原文摘录", "diagram": "按描述生成的示意图",
            "experiment": "用户导入或示例数据", "unknown": "来源待确认",
        }[self.generation]
        if self.edited:
            label += " · 已编辑"
        return label + (" · 引用可定位，生成结论待核实" if self.verification == "source_linked_review_required"
                        else " · 内容待核实")
