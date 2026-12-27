"""Identify each paper's problem from its own statements, retaining the exact quote."""
import json
import re
from typing import NamedTuple

from local_translation import chinese, translate


class Problem(NamedTuple):
    score: int
    label: str
    text: str
    origin: str
    quote: str


# These are conjunctions of evidence, not topic keywords. A method name,
# dataset name or heading on its own does not establish a research problem.
_CONCEPTS = (
    ("模态不平衡", "当文本承担主要预测作用时，如何区分非语言信号中补充文本的线索和重复信息？",
     (r"textalone.{0,30}(?:signal|predict|information)|文本.{0,8}(?:主导|主要)",
      r"nonverbal|非语言", r"complement|补充|互补", r"repeat|redundan|重复|冗余")),
    ("模态不一致", "如何处理不同模态间的信息冲突，避免语义相互抵消？",
     (r"multimodalconflict|crossmodalconflict|模态.{0,4}冲突", r"semanticcancellation|语义抵消")),
    ("时序变化与跨模态依赖", "如何同时捕捉各模态内部的时间变化和不同模态之间的依赖关系？",
     (r"intramodal(?:ity)?.{0,16}(?:dynamic|temporal)|模态内.{0,6}时序",
      r"(?:inter|cross)modal(?:ity)?.{0,20}(?:dependenc|interaction|relationship)|跨模态.{0,6}(?:依赖|交互)")),
    ("主动辅助时机", "如何权衡提供帮助的收益和打断用户的代价，选择合适的介入时机？",
     (r"timing|when(?:to|should)|时机", r"(?:value|benefit)ofassistance|辅助收益",
      r"costofinterruption|打断.{0,4}(?:成本|代价)")),
    ("跨模态关联与非语言语义", "如何利用不同模态之间的关联，从非语言信息中提取有效的语义特征？",
     (r"correlations?(?:among|between)(?:different)?modalities|crossmodalcorrelation|跨模态关联",
      r"nonverbal|非语言", r"semanticfeatures?|语义特征", r"ignor|overlook|neglect|忽略|忽视")),
    ("细粒度语义关系推理", "如何突破模态层面建模的限制，利用细粒度语义之间的关系理解复杂意图？",
     (r"modalitylevel|模态层面", r"relationalreasoning|关系推理", r"finegrainedsemantic|细粒度语义",
      r"complexintent|复杂意图", r"limitation|constrain|限制|局限")),
    ("纯文本基准的局限", "如何突破现有基准仅提供文本的限制，让意图识别充分利用多模态信息？",
     (r"intentrecognition|意图识别", r"multimodal|多模态", r"benchmark|dataset|基准|数据集",
      r"onlytext|textonly|仅.{0,5}文本|纯文本", r"restrict|limitation|限制|局限")),
    ("多轮对话中的范围外意图", "现有基准数据规模有限，如何在多轮对话中识别不属于已知意图类别的样本？",
     (r"intent|意图", r"benchmark|dataset|基准|数据集", r"limitedinscale|规模有限",
      r"outofscope|范围外", r"multiturn|多轮")),
    ("序列对齐与长程依赖", "不同模态的采样频率不一致时，如何处理序列错位并捕捉跨模态的长程依赖？",
     (r"nonalignment|unaligned", r"(?:variable|different)samplingrates", r"longrangedependenc",
      r"acrossmodalities|crossmodal")),
    ("预训练模型的多模态输入", "如何让预训练模型在原有输入之外，接收视觉和声音信息？",
     (r"pretrainedmodels?", r"(?:lack|don['’]thave|donothave).{0,40}(?:accept|process)",
      r"extra(?:modalities|inputs)", r"vision|visual", r"acoustic|audio")),
    ("模态分布差异", "如何应对不同模态的信号特性带来的数据分布差异？",
     (r"heterogeneous", r"signals", r"distributionalmodalitygap", r"challenge")),
    ("统一标注下的模态差异", "只有统一的多模态标注时，如何提取各模态特有的信息？",
     (r"unifiedmultimodal(?:label|annotation)", r"restrict|limit", r"differentiatedinformation|modalityspecific")),
)
_NEGATIVE = re.compile(
    r"priorwork|previous(?:studies|work)|futurework|relatedwork|etal\.|"
    r"(?:we|thispaper)(?:do|does|did)?not|wedon['’]t|(?:我们|本文|本研究)(?:未|不)|未来工作|后续研究|相关工作")
_GOAL = re.compile(
    r"(?:we|this(?:paper|study|work)|our(?:paper|study|work))(?:aim(?:s)?to|seek(?:s)?to|"
    r"focus(?:es)?on|explore[sd]?|investigate[sd]?|study|address(?:es)?|tackle[sd]?|examine[sd]?)|"
    r"(?:our(?:primary|main)?|the)(?:goal|objective|aim)(?:ofthis(?:paper|work|study))?isto|"
    r"^(?:objective|aim|purpose)[:：]to|^(?:研究)?目的[:：]|"
    r"(?:this(?:paper|work|study)|we)(?:consider|investigate|tackle|discuss)(?:s)?theproblemof|"
    r"(?:本文|我们|本研究)(?:旨在|致力于|研究|探讨|考察|聚焦|关注|针对|尝试解决|的目标是)|"
    r"^为(?:了)?(?:解决|克服|缓解|探讨|研究|考察)|^针对.{3,60}问题[，,]")
_QUESTION = re.compile(
    r"(?:^|[：:])(?:rq\d*[.:：)]?)?(?:how|what|which|when|why|can|does|如何|怎样|能否|是否).{6,}[?？]$|"
    r"(?:researchquestion|研究问题|^rq\d).{6,}[?？]$")
_CHALLENGE = re.compile(
    r"(?:existing|current).{0,36}?(?:methods|approaches|systems|models|datasets|benchmarks).{0,60}"
    r"(?:failto|struggle|neglect|ignore|overlook|suffer|(?:limited|restricted)(?:by|in|to)|(?:have|exhibit)limitations)|"
    r"(?:key|main|central|major)challengeis|现有(?:研究|方案|方法|模型).{0,20}(?:难以|无法|忽略|缺乏)|"
    r"(?:主要|核心|关键)(?:挑战|难点|问题)是")
_BOUNDARY = re.compile(r"(?<=[。！？?!])|(?<!et al\.)(?<!etal\.)(?<!\n\.)(?<=\.)(?!\d)|\n\s*\n", re.I)
_HEADER = re.compile(r"^(?:abstract|摘要|(?:\d+\.?)?\s*(?:introduction|引言))\s*[:：—\-]?\s*", re.I)
# Page numbers and margin marks occasionally land inside a hyphenated word.
# Ignore them for matching only. The verbatim text is used for PDF coordinates.
_WRAP = re.compile(r"(?<=[a-zA-Z])[-‐‑](?:[ \t]+[a-zA-Z])?[ \t\[\]\d]*\r?\n[\s\[\]\d]*(?=[a-z])")
_EN_LEAD = re.compile(
    r"^(?:in\s*this\s*(?:work|study|paper),?\s*)?(?:we|this\s*(?:paper|study|work))\s*"
    r"(?:aims?\s*to|seeks?\s*to|explore|investigate|examine|study)\s*(?=how|what|which|whether|why|when)", re.I)


def question_summary(text, origin):
    """Only localize display text. Never translate the substring used for PDF lookup."""
    text = re.sub(r"^(?:rq\s*\d+|research\s*question\s*\d*|研究问题\s*\d*)\s*[.:：)]\s*", "", text, flags=re.I)
    if not chinese(text):
        source = _EN_LEAD.sub("", text)
        text = translate(source)
        # OPUS can choose the transport sense of "multimodal" in ML papers.
        if re.search(r"multi[\s-]*modal\s*(?:fusion|sentiment|intent|learning|representation)", source, re.I):
            if re.search(r"multi[\s-]*modal\s*fusion", source, re.I):
                text = re.sub(r"多式联运(?:组合|融合)|多模式融合", "多模态融合", text)
            text = text.replace("多式联运", "多模态")
    if not text or not chinese(text):
        return None
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
    text = re.sub(r"(?<!\d),\s*", "，", text).replace("?", "？")
    text = re.sub(r"^(?:然而|不过|但是|尽管如此)[，、]\s*", "", text).strip()
    if origin in ("explicit", "objective"):
        text = re.sub(r"^(?:在这?项?研究中，|在本文中，)?(?:本文|本研究|本项研究|这项研究|我们)"
                      r"(?:的(?:主要)?目(?:标|的)是|旨在|致力于|试图|尝试|希望)?(?:研究|调查|探讨|考察|探索|分析|聚焦于)?"
                      r"(?:了)?\s*", "", text)
    body = text.rstrip("。？. ")
    if not chinese(body):
        return None
    if origin == "challenge":
        body = re.sub(r"^现有[^，。]{1,16}?(?:难以|无法|不能)(?=.{4,})", "如何", body)
    if origin == "objective" and re.match(r"^(?:提高|提升|降低|减少|解决|缓解|改善|优化|改进|预测|识别|检测|构建|实现|利用|设计|评估|保留|保持)", body):
        body = "如何" + body
    elif origin == "objective" and (effect := re.fullmatch(r"([^，。对]{2,30})对([^，。对]{2,30})的影响", body)):
        body = f"{effect[1]}如何影响{effect[2]}"
    asking = text.endswith("？") or re.search(r"如何|怎样|能否|是否|什么|哪些|为何|为什么|何时|多大程度", body)
    question = body + ("？" if asking else "。")
    label = re.sub(r"^(?:如何|怎样|能否|是否|本文|本研究|我们)\s*", "", body) or body
    return (label if len(label) <= 20 else label[:19].rstrip("，、 ") + "…"), question


def local_problems(text):
    """Rank opening statements only. Never construct a quote from separate passages."""
    for raw in _BOUNDARY.split(text):
        quote = _HEADER.sub("", raw.strip()).strip()
        if not 8 <= len(quote) <= 520:
            continue
        # Vertical arXiv stamps can put stray letters and a lone dot in a sentence.
        clean = re.sub(r"\r?\n[ \t]*\.[ \t]*\r?\n(?=[a-z])", " ", quote)
        clean = re.sub(r"(?<=[a-z])\r?\n\d{1,2}\r?\n(?=[a-z])", " ", clean)
        clean = " ".join(_WRAP.sub("", clean).split())
        key = re.sub(r"[\s\-‐‑–\u00ad]", "", clean).casefold()
        if _NEGATIVE.search(key) or re.search(r"https?://|@|doi\.org", key):
            continue
        if _QUESTION.search(key):
            explicit = re.search(r"researchquestion|研究问题|^rq\d", key)
            yield Problem(95 if explicit else 75, "", clean, "explicit", quote)
            continue
        for label, question, requirements in _CONCEPTS:
            if (all(re.search(pattern, key) for pattern in requirements)
                    and re.search(r"our(?:model|method|system)|we(?:propose|model|explicitly)|this|existing|"
                                  r"challenge|limitation|timingpredictor|pretrainedmodels?|本文|我们|本研究|现有", key)):
                yield Problem(90, label, question, "local", quote)
        if len(clean) > 330 or not re.search(r"[.。！？?!]$", clean):
            continue
        goal = _GOAL.search(key)
        if goal and goal.start() <= 48 and len(key) - goal.end() >= 6 and not re.search(
                r"^(?:inour|inthe)experiments?,|^we(?:study|investigate)the.{0,55}datasets?for", key):
            yield Problem(60, "", clean, "objective", quote)
        elif _CHALLENGE.search(key):
            yield Problem(45, "", clean, "challenge", quote)
        elif (re.search(r"(?:we|thispaper)(?:propose|design|introduce|develop)", key)
              and (purpose := re.search(r"in\s*order\s*to\s*(.{10,170})[.]$", clean, re.I))):
            # Keep the quoted method sentence intact, but display its purpose.
            action = re.sub(r"taskrelated", "task-related", purpose[1], flags=re.I)
            yield Problem(50, "", "How can we " + action + "?", "objective", quote)
        elif re.search(r"(?:we(?:introduce|propose|present|develop)|thispaper(?:presents|proposes)|"
                       r"(?:我们|本文)(?:提出|设计)).{3,120}(?:to(?:address|solve|improve|reduce|detect|predict|identify|model)|"
                       r"for(?:thetaskof|predicting|detecting|estimating|recognizing|measuring|learning)|"
                       r"用于|以解决|用以).{5,}", key):
            yield Problem(40, "", clean, "objective", quote)


def saved_questions(db, key, version, generation, notes, has_profiles):
    """Return only current, single-quote notes. The caller rechecks the actual chunk."""
    for note in notes:
        if note.get("kind") == "problem":
            yield note.get("text"), note.get("proof"), "insight"
    if not has_profiles:
        return
    row = db.execute("""SELECT content FROM document_profiles
        WHERE doc_id=? AND generation=? AND version_id=? ORDER BY updated_at DESC LIMIT 1""",
                     (key, generation, version)).fetchone()
    if not row:
        return
    try:
        card = json.loads(row[0])
        facet = "research_problem" if card.get("schema_version") == "paper-card-v2" else "research_question"
        selected = card["fields"][facet]
        for note in card["notes"]:
            if (note["id"] in selected and note["facet"] == facet
                    and len(note["evidence"]) == 1):
                yield note["text"], note["evidence"][0], "profile"
    except (ValueError, KeyError, TypeError, AttributeError):
        return
