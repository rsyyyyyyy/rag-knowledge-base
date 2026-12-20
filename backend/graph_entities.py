"""Local, version-scoped extraction of evidence-backed paper-to-concept links."""
import re
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from threading import Lock


# Aliases identify candidates only. Establishing how the paper uses a concept
# requires additional contextual evidence. Keep different benchmark releases apart.
_DATASETS = re.compile(
    r"MIntRec(?:\s*\d+(?:\.\d+)*)?(?:[-‑]OOD)?|IEMOCAP(?:[-‑]DA)?|"
    r"(?:CMU[-‑])?MOSE?I|ImageNet(?:[-‑]1K)?|CIFAR[-‑]?(?:10|100)(?!\d)|"
    r"MNIST|COCO(?:[ \t]*20(?:14|17))?|SQuAD(?:[ \t]*\d\.\d)?|"
    r"NTU[ \t]*RGB\+D(?:[ \t]*(?:60|120))?|MELD(?:[-‑]DA)?|LibriSpeech",
    re.I,
)
# Discover additional named benchmarks in conventional dataset declarations.
_IDENTIFIER = r"[A-Z][A-Za-z0-9]{1,24}(?:[-_][A-Za-z0-9]{1,12}){0,3}(?:[ \t]*\d+\.\d+)?"
_NEW_DATASET = re.compile(
    rf"(?<![A-Za-z0-9-])({_IDENTIFIER})[ \t]*(?i:dataset|benchmark|数据集|基准集)"
    rf"|(?i:(?:dataset|benchmark|数据集|基准集)[ \t:：]+)({_IDENTIFIER})(?![A-Za-z0-9-])"
)
_METHODS = re.compile(
    r"MAG-\s*BERT|TCL-\s*MAP|SDIF-\s*DA|MVCL-\s*DAF|MIntOOD|MISA|MulT(?![a-z])|"
    r"RoBERTa|BERT|WavLM|(?:Swin[ \t]*)?Transformer(?:s)?|ResNet[- ]?\d+|"
    r"CLIP(?![A-Z])|LSTM|GPT-4o?|GraphSAGE|XGBoost|BM25|TF-IDF|"
    r"(?<![A-Z])(?:GCN|GNN|CNN|SVM|RAG)(?![A-Z])"
)
_NAMED_METHOD = re.compile(
    r"(?:[Ww]e\s+(?:propose|introduce|develop|compare\s+against)|"
    r"我们(?:提出|设计)|本文(?:提出|设计))\s*"
    r"(?:[a-zA-Z \t-]{5,75}[\(（])?([A-Z][A-Z0-9-]{2,14})(?![A-Za-z0-9-])"
)
# Long forms also work on PDFs without inter-word spaces.
_PHRASES = {
    "topic": {
        "多模态意图识别": ("multimodalintentrecognition",),
        "多模态情感分析": ("multimodalsentimentanalysis",),
        "主动式辅助": ("proactiveassistance", "主动辅助"),
        "工作记忆建模": ("workingmemorymodeling", "workingmemorymodelling"),
        "人体动作识别": ("humanactionrecognition", "humanactivityrecognition"),
        "目标检测": ("objectdetection",),
        "图像分类": ("imageclassification",),
        "图像分割": ("imagesegmentation",),
        "语音识别": ("speechrecognition",),
        "机器翻译": ("machinetranslation",),
        "检索增强生成": ("retrieval-augmentedgeneration", "retrievalaugmentedgeneration"),
    },
    "method": {
        "对比学习": ("contrastivelearning",),
        "双通路推理": ("dual-pathwayreasoning", "双路径推理"),
        "残差分解": ("residualdecomposition",),
        "图卷积网络": ("graphconvolutionalnetwork",),
        "强化学习": ("reinforcementlearning",),
        "迁移学习": ("transferlearning",),
        "知识蒸馏": ("knowledgedistillation",),
    },
    "problem": {
        "模态不一致": ("multimodalinconsistency", "multimodalinconsistencies", "多模态不一致"),
        "模态不平衡": ("modalityimbalance", "模态失衡"),
        "模态缺失": ("missingmodalities", "missingmodality"),
        "类别不平衡": ("classimbalance",),
        "数据稀缺": ("datascarcity",),
    },
}
_METRICS = re.compile(r"(?<![A-Z])(?:ACC|WF1|F1|AUROC|AUC|RMSE|MAE|BLEU|ROUGE-L|mAP|IoU|WER)(?![A-Z0-9])"
                      r"|准确率|召回率|精确率|(?i:\baccuracy\b|\bprecision\b|\brecall\b)")
_METRIC_ALIAS = {"准确率": "ACC", "accuracy": "ACC", "召回率": "Recall", "recall": "Recall",
                 "precision": "Precision", "精确率": "Precision"}
_VERBS = {
    "uses": "使用", "mentions": "提及", "compares": "对比基线", "studies": "研究方向",
    "measures": "评价指标", "authored": "署名作者", "addresses": "研究问题", "limitation": "报告局限",
}
_DESCRIPTIONS = {
    "dataset": "数据集或实验基准", "method": "模型或技术方法", "topic": "研究主题",
    "metric": "实验评价指标", "problem": "研究中的问题或限制", "author": "按论文署名匹配，同名可能对应不同作者",
}
_LIMITS = {"dataset": 8, "method": 9, "metric": 6, "topic": 4, "problem": 3}
_CACHE = OrderedDict()
_LOCK = Lock()


def _slug(value):
    return sha256(value.encode()).hexdigest()[:24]


def _compact(value):
    return re.sub(r"(?<=[A-Za-z])-\s*\n(?=[a-z])|\s+", "", value).lower()


def _sentence(text, start, end):
    # Retain decimal points in names and result values.
    left = text[max(0, start-185):start]
    right = text[end:end+115]
    end_mark = r"(?<!et al)(?<!etal)(?<!\d)\.(?!\d)|[。!?！？]"
    left = re.split(end_mark, left)[-1]
    right = re.split(end_mark, right)[0]
    table = re.search(r"(?i)(?:table|表)\s*\d+\s*[:：]?", left)
    if table:
        left = left[table.start():]
    return left, right


def _candidates(text):
    for match in _DATASETS.finditer(text):
        value = re.sub(r"\s", "", match[0]).replace("‑", "-")
        value = re.sub(r"^mintrec(?=\d)", "MIntRec ", value, flags=re.I)
        yield "dataset", value, match.span()
    for match in _NEW_DATASET.finditer(text):
        value = match[1] or match[2]
        if not _DATASETS.search(value) and not _METHODS.search(value) and re.search(r"[a-z0-9][A-Z]|[A-Z]{2}|\d", value):
            yield "dataset", value, match.span(1 if match[1] else 2)
    for match in _METHODS.finditer(text):
        value = re.sub(r"-\s+", "-", match[0])
        yield "method", value.removesuffix("s"), match.span()
    for match in _NAMED_METHOD.finditer(text):
        if not (_DATASETS.search(match[1]) or _METRICS.search(match[1]) or _METHODS.search(match[1])):
            yield "method", match[1], match.span(1)
    for match in _METRICS.finditer(text):
        yield "metric", _METRIC_ALIAS.get(match[0].lower(), match[0]), match.span()
    # Offsets map a space-free phrase back to an unchanged excerpt for quote_span.
    positions = [i for i, ch in enumerate(text) if not ch.isspace()]
    compact = "".join(text[i] for i in positions).lower()
    for kind, labels in _PHRASES.items():
        for label, aliases in labels.items():
            for alias in (label, *aliases):
                pos = compact.find(alias)
                if pos >= 0 and pos + len(alias) <= len(positions):
                    yield kind, label, (positions[pos], positions[pos + len(alias) - 1] + 1)
                    break


def _classify(kind, left, right, early, baseline_list):
    """Return the strongest supported verb and priority, without promoting a name alone."""
    prefix, suffix = _compact(left), _compact(right)
    around = prefix + "#" + suffix
    if re.search(r"donot|didnot|notuse|doesnot|neither|never|cannot|without|futurework|previouswork|"
                 r"previousstudies|priorwork|不使用|未(?:使用|在|采用|进行)|没有|未来|以往研究|未能|并非|尚未", around):
        return "mentions", 0 if kind == "metric" else 1
    if kind == "dataset":
        if re.search(r"(?:table\d+.{0,105}results|mainresults|ourexperimentalresults|"
                     r"实验结果|主实验|实验对比|性能对比|对比结果)", prefix) or re.search(
                     r"^.{0,28}(?:上的实验结果|上的对比结果|上的性能对比)", suffix):
            return "uses", 10
        if re.search(r"we(?:conduct|perform|run|evaluat|test|train|experiment|use|adopt)|ourexperiments|"
                     r"我们(?:使用|采用|选取)|本文(?:使用|采用|选取)|实验(?:采用|使用|选用)", prefix) or re.search(
                     r"(?:数据集)?上(?:开展|进行|验证|评估|训练|测试)|(?:dataset)?(?:was|is)usedinourexperiments", suffix):
            return "uses", 8
    if kind == "method":
        if baseline_list or re.search(r"wecompare(?:d)?.{0,40}(?:with|against)|对比方法|对比模型|基线|我们(?:对比|比较)", prefix) or re.search(
                r"^(?:as(?:a|our)?baseline|作为(?:对比|基线))", suffix):
            return "compares", 8
        if re.search(r"we(?:use|employ|adopt|utilize|apply|introduce|propose|design|develop)|our(?:method|model|approach)uses|"
                     r"我们(?:使用|采用|提出)|本文(?:使用|采用|提出)|本研究采用", prefix):
            return "uses", 7
    if kind == "metric":
        if re.search(r"metric|evaluation|achieve|report|performance|准确率|采用|评估|评价|指标|达到|结果", around):
            return "measures", 8
        if re.search(r"↑|↓|%|\d+\.\d{1,3}", around):
            return "measures", 6
        return "mentions", 0
    if kind == "topic" and ((early and not re.search("from|previous|existing|以往|现有", prefix))
                            or re.search(r"we(?:study|investigate|focus)|研究|聚焦", prefix)):
        return "studies", 8
    if kind == "problem":
        if re.search(r"ourlimitations|ourmodel(?:still|suffers)|本方法仍|本研究局限", prefix):
            return "limitation", 9
        if re.search(r"^(?:mitigat|address|solv|tackl|alleviat)|we.{0,65}(?:mitigat|address|solv|tackl|alleviat)|缓解|针对|解决|应对", prefix):
            return "addresses", 8
    return "mentions", 2


def _entity(kind, label):
    canonical = re.sub(r"\s+", " ", label).strip().casefold()
    return {"id": "entity:" + kind + ":" + _slug(canonical), "kind": kind, "label": label,
            "description": _DESCRIPTIONS[kind]}


def _edge(paper, entity, kind, proof=None):
    source, target = paper["id"], entity["id"]
    link = {"id": "link:" + _slug(source + ":" + target), "source": source, "target": target,
            "kind": kind, "label": _VERBS[kind]}
    if proof:
        link["proof"] = proof
        page = proof.get("page_index")
        ref = f"第 {page + 1} 页" if page is not None else "正文"
        link["detail"] = (f"{ref}出现该词，尚不能确认具体用途。" if kind == "mentions"
                          else f"根据{ref}的原文识别，请核对所示片段。")
    else:
        link["detail"] = "来自文献作者字段，按署名匹配。"
    return entity, link


def _paper_entities(db, paper, version, generation):
    from research_discovery import REFERENCE, _reference_source

    for name in paper.get("authors", [])[:6]:
        if 1 < len(name) <= 80 and name.strip().lower() not in {"unknown", "未知", "匿名"}:
            yield _edge(paper, _entity("author", name), "authored")

    best = {}
    rows = db.execute("SELECT id,content FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 180",
                      (generation,))
    for order, (chunk, raw) in enumerate(rows):
        parts = REFERENCE.split(raw, maxsplit=1)
        text = parts[0]
        baseline_list = re.search(r"baselinesand|comparativebaselines|comparisonmethods:|methodsasbaselines:", _compact(text[:170]))
        for kind, label, (start, end) in _candidates(text):
            key = kind, label.casefold()
            left, right = _sentence(text, start, end)
            listed = baseline_list and label not in _PHRASES["method"] and not re.search(
                r"\]\s*(?:introduc|employ|us(?:e|ing)|integrat|adopt)", left, re.I)
            verb, score = _classify(kind, left, right, order < 7, listed)
            if score == 0 or (key in best and best[key][0] >= score):
                continue
            fragment = (left + text[start:end] + right).strip()
            if len(fragment) < 8:
                fragment = text[max(0, start - 35):end + 35].strip()
            best[key] = score, chunk, fragment, verb, label
        if len(parts) > 1:
            break

    # Materialize coordinate maps only for selected proof paragraphs, once per chunk.
    selected = {}
    counts = dict.fromkeys(_LIMITS, 0)
    for (kind, _), (_, chunk, quote, verb, label) in sorted(best.items(), key=lambda item: -item[1][0]):
        if counts[kind] >= _LIMITS[kind]:
            continue
        if chunk not in selected:
            selected[chunk] = db.execute("SELECT id,content,metadata FROM indexed_chunks WHERE generation=? AND id=?",
                                         (generation, chunk)).fetchone()
        row = selected[chunk]
        if row is None:
            continue
        try:
            proof = _reference_source(paper, version, row, quote)
        except (KeyError, TypeError, ValueError):
            # An unreadable legacy source map must not block the rest of the graph.
            continue
        if proof:
            counts[kind] += 1
            yield _edge(paper, _entity(kind, label), verb, proof)


def extract_entities(db, papers, versions):
    """Cache per generation, independent of the user's current paper selection.

    Generations are immutable. Keep a bounded process-local cache for file-backed
    libraries; transient SQLite databases do not have a stable identity.
    """
    db_path = db.execute("PRAGMA database_list").fetchone()[2]
    entities, links = {}, {}
    for paper in papers:
        version, generation = versions[paper["id"]]
        key = (db_path, paper["id"], version, generation, paper["filename"], tuple(paper.get("authors", ())))
        with _LOCK:
            found = _CACHE.get(key)
            if found is not None:
                _CACHE.move_to_end(key)
        if found is None:
            found = list(_paper_entities(db, paper, version, generation))
            if db_path:
                with _LOCK:
                    _CACHE[key] = found
                    while len(_CACHE) > 128:
                        _CACHE.popitem(last=False)
        for node, edge in deepcopy(found):
            entities.setdefault(node["id"], node)
            links[edge["id"]] = edge
    return list(entities.values()), list(links.values())
