"""Local, version-scoped extraction of evidence-backed paper-to-concept links."""
import re
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from threading import Lock

from graph_authors import ROLE_LABELS, author_roles
from graph_methods import baseline_list, method_candidates, method_role
from graph_problems import local_problems, question_summary, saved_questions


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
_IDENTIFIER = (r"[A-Z][A-Za-z]{1,24}(?:\d+[A-Za-z]*)?(?:[-_][A-Za-z0-9]{1,12}){0,3}"
               r"(?:(?:[ \t]*[vV]?\d+)?(?:\.\d+){1,3}|[ \t]+[vV]?\d{1,4})?(?:[-_][A-Za-z0-9]+)?")
_NEW_DATASET = re.compile(
    rf"(?<![A-Za-z0-9-])({_IDENTIFIER})[ \t]*(?i:dataset|benchmark|数据集|基准集)"
    rf"|(?i:(?:dataset|benchmark|数据集|基准集)[ \t:：]+)({_IDENTIFIER})(?![A-Za-z0-9-])"
)
# All-caps PDF headings turn ordinary syntax into apparent identifiers.
_HEADING_WORDS = frozenset(
    "a an the this these our for of to on by at as in from and or with without using used is are was were "
    "has have contains includes benchmark dataset data datasets benchmarks evaluation results training test "
    "testing validation public new large large-scale".split()
)
_METHODS = re.compile(
    r"MAG-\s*BERT|TCL-\s*MAP|SDIF-\s*DA|MVCL-\s*DAF|MIntOOD|MISA|MulT(?![a-z])|"
    r"RoBERTa|BERT|WavLM|(?:Swin[ \t]*)?Transformer(?:s)?|ResNet[- ]?\d+|"
    r"CLIP(?![A-Z])|LSTM|GPT-4o?|GraphSAGE|XGBoost|BM25|TF-IDF|"
    r"(?<![A-Z])(?:GCN|GNN|CNN|SVM|RAG)(?![A-Z])"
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
_METRICS = re.compile(r"(?<![A-Z])(?:ACC|WF1|WP|WR|F1|AUROC|AUC|RMSE|MAE|BLEU|ROUGE-L|mAP|IoU|WER)(?![A-Z0-9])"
                      r"|准确率|召回率|精确率|(?i:\baccuracy\b|\bprecision\b|\brecall\b)")
_METRIC_ALIAS = {"准确率": "ACC", "accuracy": "ACC", "召回率": "Recall", "recall": "Recall",
                 "precision": "Precision", "精确率": "Precision"}
# Used by both the canvas tooltip and the detail pane. Keep each within three lines.
_METRIC_DESCRIPTIONS = {
    "ACC": "准确率衡量全部样本中预测正确的比例，越高越好。",
    "Precision": "精确率衡量预测为某类的样本中，真正属于该类的比例。越高，误报占比越低。",
    "Recall": "召回率衡量实际属于某类的样本中，被模型正确找出的比例。越高，漏检越少。",
    "F1": "F1 分数是精确率和召回率的调和平均，用于综合衡量误报和漏检。越高越好。",
    "WF1": "加权 F1 按各类的真实样本数对各类 F1 加权平均，样本多的类别影响更大。",
    "WP": "加权精确率按各类别的权重汇总精确率，具体权重以原文为准。",
    "WR": "加权召回率按各类别的权重汇总召回率，具体权重以原文为准。",
    "AUROC": "ROC 曲线下面积衡量模型区分正负样本的能力。越大，区分能力越强。",
    "AUC": "曲线下面积概括模型在不同阈值下的总体表现。具体含义取决于论文采用的曲线。",
    "RMSE": "均方根误差衡量预测值与真实值的偏差，对大误差更敏感。越小越好。",
    "MAE": "平均绝对误差衡量预测值与真实值平均相差多少。越小越好。",
    "BLEU": "衡量译文与参考译文的词组匹配程度，并惩罚过短的译文。越高越好。",
    "ROUGE-L": "用最长公共子序列衡量生成文本与参考文本在内容和顺序上的重合程度。",
    "mAP": "平均精度均值汇总各类别或查询的平均精度，衡量检测或检索的整体表现。",
    "IoU": "交并比衡量预测区域与真实区域的重合程度，等于交集面积除以并集面积。",
    "WER": "词错误率衡量语音转写中替换、删除和插入的词数之和占参考词数的比例。越低越好。",
}
_VERBS = {
    "uses": "使用", "mentions": "提及", "compares": "对比基线", "studies": "研究方向",
    "measures": "评价指标", "authored": "署名作者", "addresses": "研究问题", "limitation": "报告局限",
    "pretrains": "预训练数据", "auxiliary": "辅助指标",
}
_DATASET_ROLES = {"evaluation": "实验评测", "training": "模型训练", "validation": "验证集",
                  "unspecified": "使用数据", "pretraining": "预训练数据"}
_DESCRIPTIONS = {
    "dataset": "数据集或实验基准", "method": "模型或技术方法", "topic": "研究主题",
    "problem": "研究中的问题或限制", "author": "按论文署名匹配，同名可能对应不同作者",
}
_LIMITS = {"dataset": 12, "method": 36, "metric": 20, "topic": 6, "problem": 3}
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
    dataset_spans = set()
    for match in _DATASETS.finditer(text):
        value = re.sub(r"\s", "", match[0]).replace("‑", "-")
        value = re.sub(r"^mintrec(?=\d)", "MIntRec ", value, flags=re.I)
        if value.casefold().startswith("coco"):
            if value[:4] != "COCO" and not re.search("dataset|benchmark|数据集", text[match.end():match.end()+40], re.I):
                continue
            value = value.upper()
        suffix = re.match(r"(?:[-_‑][A-Za-z0-9]{1,12}|[ \t]+[vV]\d+)(?:\.\d+)*", text[match.end():])
        if suffix:
            value += suffix[0].replace("‑", "-")
        span = match.start(), match.end() + (suffix.end() if suffix else 0)
        dataset_spans.add(span)
        yield "dataset", value, span
    for match in _NEW_DATASET.finditer(text):
        value = match[1] or match[2]
        if value.casefold() in _HEADING_WORDS:
            continue
        if not _DATASETS.search(value) and not _METHODS.search(value) and re.search(r"[a-z0-9][A-Z]|[A-Z]{2}|\d", value):
            span = match.span(1 if match[1] else 2)
            dataset_spans.add(span)
            yield "dataset", value, span
    for method in method_candidates(text, _METHODS, _DATASETS, _METRICS):
        if method[2] not in dataset_spans:
            yield method
    for match in _METRICS.finditer(text):
        if match[0] in {"WP", "WR"} and not re.search(
                r"(?:weight(?:ed)?\s*(?:precision|recall)|\bWF1\b|\bF1\b|加权(?:精确率|召回率))",
                text[max(0, match.start()-110):match.end()+110], re.I):
            continue
        yield "metric", _METRIC_ALIAS.get(match[0].lower(), match[0]), match.span()
    # Single-letter symbols are not metrics by themselves. Accept paired
    # precision/recall columns only in a classification table with an F1 heading.
    for line in re.finditer(r"(?m)^.*\bW?F1\b.*$", text):
        if not re.search(r"\bP\b.{0,18}\bR\b", line[0]) or not re.search(r"ACC|WF1|↑|↓", line[0]):
            continue
        for marker in re.finditer(r"\b[PR]\b", line[0]):
            offset = line.start() + marker.start()
            yield "metric", "Precision" if marker[0] == "P" else "Recall", (offset, offset+1)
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
                 r"previousstudies|priorwork|wasnotused|isnotused|不使用|未(?:使用|在|采用|进行)|没有|未来|以往研究|未能|并非|尚未", around):
        return "mentions", 0 if kind == "metric" else 1
    if kind == "dataset":
        if (re.search(r"pre-?train(?:ing|ed)?(?:on|with|using|from|data|dataset)?(?:the)?(?:ms)?$|"
                      r"预训练(?:数据集|语料)(?:采用|选用|使用)?$", prefix)
                or re.match(r"^(?:dataset|数据集|语料)?(?:上进行|上|is|was|用于|用作|作为|for|isusedfor|wasusedfor)?"
                            r"(?:预训练|pre-?train)", suffix)):
            return "pretraining", 9
        if re.search(r"(?:table\d+.{0,105}results|mainresults|ourexperimentalresults|"
                     r"实验结果|主实验|实验对比|性能对比|对比结果|we(?:also)?(?:evaluat|test|benchmark)|"
                     r"我们(?:评估|测试|评测)|本文(?:评估|测试|评测))", prefix) or re.search(
                     r"^.{0,28}(?:上的实验结果|上的对比结果|上的性能对比|上(?:评估|测试|评测)|"
                     r"用于(?:评测|测试)|(?:used)?for(?:evaluation|testing))", suffix):
            return "evaluation", 10
        if re.search(r"we(?:also)?train|training(?:on|data)|训练(?:集|数据)", prefix) or re.match(
                r"^(?:dataset|数据集)?(?:用于训练|上训练|fortraining)", suffix):
            return "training", 8
        if re.search(r"wevalidate|validationset|验证集", prefix) or re.match(
                r"^(?:dataset|数据集)?(?:用于验证|上验证|forvalidation)", suffix):
            return "validation", 8
        if re.search(r"we(?:conduct|perform|run|evaluat|test|train|experiment|use|adopt)|ourexperiments|"
                     r"我们(?:使用|采用|选取)|本文(?:使用|采用|选取)|实验(?:采用|使用|选用)", prefix) or re.search(
                     r"(?:数据集)?上(?:开展|进行|验证|评估|训练|测试)|(?:dataset)?(?:was|is)usedinourexperiments", suffix):
            return "unspecified", 7
    if kind == "method":
        return method_role(prefix, suffix, baseline_list)
    if kind == "metric":
        if re.search(r"threshold|阈值|tracking|consider.{0,50}if|跟踪", around) and not re.search(
                r"evaluationmetric|wereport|实验结果|评价指标", around):
            return "auxiliary", 5
        if re.search(r"metric|evaluation|achieve|report|performance|准确率|采用|评估|评价|指标|达到|结果", around):
            return "measures", 8
        if re.search(r"↑|↓|%|\d+\.\d{1,3}", around):
            return "measures", 6
        return "mentions", 0
    if kind == "topic":
        if re.search(r"mention|relatedwork|forinstance|forexample|suchas|背景|提到|提及|例如|相关工作", around):
            return "mentions", 2
        # An auxiliary task in an opening paragraph is not necessarily a topic.
        if re.search(r"we(?:study|investigate|focus)|(?:我们|本文|本研究).{0,8}(?:研究|聚焦|探讨)", prefix):
            return "studies", 8
        if re.match(r"^(?:isour(?:task|goal|focus)|是本文(?:的)?(?:任务|目标))", suffix) or re.search(
                r"(?:^|[;；])(?:keywords|关键词|indexterms)[:：]?$", prefix):
            return "studies", 8
        if early and not re.search(r"ccsconcepts|from|previous|existing|we(?:use|employ|adopt)|以往|现有|采用|使用", prefix):
            return "studies", 8
    if kind == "problem":
        if re.search(r"ourlimitations|ourmodel(?:still|suffers)|本方法仍|本研究局限", prefix):
            return "limitation", 9
        if not re.search(r"etal\.|priorwork|existingmethods|现有研究|过去的工作|他人|(?:本文|本研究|我们)(?:不|未)", prefix) and re.search(
                r"^(?:mitigat|address|solv|tackl|alleviat)|we.{0,65}(?:mitigat|address|solv|tackl|alleviat)|"
                r"(?:我们|本文|本研究).{0,48}(?:缓解|针对|解决|应对)|^(?:缓解|针对|解决|应对)", prefix):
            return "addresses", 8
    return "mentions", 2


def _entity(kind, label):
    canonical = re.sub(r"\s+", " ", label).strip().casefold()
    if kind == "dataset":
        canonical = re.sub(r"(?<=[a-z])\s+(?=v?\d)", "", canonical)
    description = _METRIC_DESCRIPTIONS[label] if kind == "metric" else _DESCRIPTIONS[kind]
    return {"id": "entity:" + kind + ":" + _slug(canonical), "kind": kind, "label": label,
            "description": description}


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


def _problem_edge(paper, label, question, origin, proof):
    # Only canonical problem concepts may be shared across papers. Two long
    # questions beginning with the same words need distinct nodes.
    if label:
        node = _entity("problem", label)
    else:
        summary = question_summary(question, origin)
        if not summary:
            return None
        identity = _slug(paper["id"] + "\n" + question)
        label, question = summary
        node = _entity("problem", label)
        node.update(id="entity:problem:" + identity, description=question)
    node, link = _edge(paper, node, "addresses", proof)
    link.update(question=question, question_origin=origin)
    return node, link


def _verified_proof(db, paper, version, generation, chunk, quote):
    from research_discovery import _reference_source
    row = db.execute("SELECT id,content,metadata FROM indexed_chunks WHERE generation=? AND id=?",
                     (generation, chunk)).fetchone()
    if row:
        try:
            return _reference_source(paper, version, row, quote)
        except (KeyError, TypeError, ValueError):
            return None


def _paper_entities(db, paper, version, generation):
    from research_discovery import REFERENCE, _reference_source

    byline_sources = {}
    for name, roles, evidence, metadata_name in author_roles(db, paper, version, generation):
        node, link = _edge(paper, _entity("author", name), "authored")
        link["author_roles"] = roles
        if roles:
            link["label"] = " / ".join(ROLE_LABELS[r] for r in roles)
        if evidence:
            link["detail"] = "依据首页署名和作者声明识别，请核对原文。"
            examples = []
            for chunk, quote in evidence:
                if (chunk, quote) not in byline_sources:
                    byline_sources[chunk, quote] = _verified_proof(db, paper, version, generation, chunk, quote)
                if source := byline_sources[chunk, quote]:
                    examples.append(source)
            if examples:
                link.update(proof=examples[0], examples=examples)
        elif roles:
            link["detail"] = "依据文献署名顺序，列于首位。"
        if name != metadata_name:
            link["metadata_name"] = metadata_name
            link["detail"] = f"首页署名 {name}，元数据为 {metadata_name}。拼写不同，请核对作者身份。"
        yield node, link

    best, problems = {}, []
    opening = True
    rows = db.execute("SELECT id,content FROM indexed_chunks WHERE generation=? ORDER BY rowid LIMIT 180",
                      (generation,))
    title = _compact(paper.get("title", ""))
    for order, (chunk, raw) in enumerate(rows):
        parts = REFERENCE.split(raw, maxsplit=1)
        text = parts[0]
        if opening and order < 18:
            # In particular don't import someone else's research goals from Related Work.
            sections = re.split(r"(?im)^\s*(?:\d+(?:\.\d+)*\.?\s*)?(?:related\s*works?|"
                                r"literature\s*review|references|相关工作|文献综述|参考文献)\s*$", text, maxsplit=1)
            opening = len(sections) == 1
            problems.extend((candidate, chunk) for candidate in local_problems(sections[0]))
        has_baselines = baseline_list(_compact(text))
        if opening and order < 7 and title:
            # Out-of-vocabulary fields may still have a clear objective.
            # Restrict new labels to concise verbatim phrases also in the
            # paper's title and do not replace a more specific known alias.
            for goal in re.finditer(r"(?i)(?:\bwe (?:study|focus on|investigate)|本文(?:研究|聚焦于)|本研究关注)"
                                    r"\s*([^\d.,;:?!。\n，；：？！()（）]{4,68})[.,;:?!。，；：？！]", text):
                label = goal[1].strip()
                compact = _compact(label)
                if (compact in title and len(compact) >= 4 and len(label.split()) <= 7
                        and not re.search(r"(?i)^(?:the |how |whether |our |a |an |not |如何|是否|一种)", label)
                        and not any(x in compact for n, aliases in _PHRASES["topic"].items() for x in (n, *aliases))):
                    best.setdefault(("topic", label.casefold()), (8, chunk, goal[0], "studies", label))
        for kind, label, (start, end) in _candidates(text):
            key = kind, re.sub(r"(?<=[a-z])\s+(?=v?\d)", "", label.casefold()) if kind == "dataset" else label.casefold()
            left, right = _sentence(text, start, end)
            listed = has_baselines and label not in _PHRASES["method"] and not re.search(
                r"\]\s*(?:introduc|employ|us(?:e|ing)|integrat|adopt)", left, re.I)
            # Being near the abstract is not enough. Require title overlap
            # or explicit task language for a research direction.
            in_title = (kind == "topic" and _compact(text[start:end]) in title)
            verb, score = _classify(kind, left, right, in_title and opening and order < 7, listed)
            if score == 0 or (key in best and best[key][0] >= score):
                continue
            fragment = (left + text[start:end] + right).strip()
            if len(fragment) < 8:
                fragment = text[max(0, start - 35):end + 35].strip()
            best[key] = score, chunk, fragment, verb, label
        if len(parts) > 1:
            break

    # A verified opening statement can refine a keyword or replace a mere mention.
    # Preserve any other explicitly supported problems.
    addressed = any(k == "problem" and v[3] == "addresses" for (k, _), v in best.items())
    main = None
    for candidate, chunk in sorted(problems, key=lambda pair: -pair[0].score):
        if candidate.score < 90 and addressed:
            break
        proof = _verified_proof(db, paper, version, generation, chunk, candidate.quote)
        if proof:
            main = _problem_edge(paper, candidate.label, candidate.text, candidate.origin, proof)
            if not main:
                continue
            best.pop(("problem", candidate.label.casefold()), None)
            yield main
            break

    # Materialize coordinate maps only for selected proof paragraphs, once per chunk.
    selected = {}
    counts = dict.fromkeys(_LIMITS, 0)
    counts["problem"] = int(main is not None)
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
            if kind == "dataset" and verb in _DATASET_ROLES:
                relation = "pretrains" if verb == "pretraining" else "uses"
                node, link = _edge(paper, _entity(kind, label), relation, proof)
                link.update(dataset_role=verb, label=_DATASET_ROLES[verb])
                yield node, link
            elif verb == "addresses":
                yield _problem_edge(paper, label, f"如何应对{label}？", "local", proof)
            elif verb == "proposed":
                node, link = _edge(paper, _entity(kind, label), "uses", proof)
                link.update(method_role="proposed", label="本文提出")
                yield node, link
            else:
                yield _edge(paper, _entity(kind, label), verb, proof)


def extract_entities(db, papers, versions, insights=None):
    """Cache per generation, independent of the user's current paper selection.

    Generations are immutable. Keep a bounded process-local cache for file-backed
    libraries; transient SQLite databases do not have a stable identity.
    """
    db_path = db.execute("PRAGMA database_list").fetchone()[2]
    entities, links = {}, {}
    has_profiles = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_profiles'").fetchone()
    for paper in papers:
        version, generation = versions[paper["id"]]
        key = (db_path, paper["id"], version, generation, paper["filename"], paper.get("title"),
               tuple(paper.get("authors", ())))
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
        # AI notes and cards can change without a new indexing generation.
        # Do not freeze them inside the immutable chunk cache.
        current = deepcopy(found)
        if not any(e.get("question_origin") in {"explicit", "local"} for _, e in current):
            notes = (insights or {}).get(paper["id"], [])
            for text, source, origin in saved_questions(db, paper["id"], version, generation, notes, has_profiles):
                if (not isinstance(text, str) or not text.strip() or not isinstance(source, dict)
                        or source.get("id") != paper["id"] or not isinstance(source.get("excerpt"), str)
                        or not isinstance(source.get("chunk_id"), str)
                        or any(source.get(k) and source[k] != version for k in ("version_id", "document_version_id"))):
                    continue
                proof = _verified_proof(db, paper, version, generation, source["chunk_id"], source["excerpt"])
                if proof:
                    problem = _problem_edge(paper, "", text.strip(), origin, proof)
                    if not problem:
                        continue
                    current = [(n, e) for n, e in current if e["kind"] != "addresses"]
                    current.append(problem)
                    break
        for node, edge in current:
            entities.setdefault(node["id"], node)
            links[edge["id"]] = edge
    return list(entities.values()), list(links.values())
