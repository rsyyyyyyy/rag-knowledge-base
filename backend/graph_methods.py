"""Identify named methods and their roles in a paper, preserving original PDF offsets."""
import re


# A PDF text layer can concatenate the verb, name and following words. Look
# ahead at capitals so a name starting inside such a run remains discoverable.
_NAME = re.compile(r"(?<![A-Z0-9])(?=([A-Z][A-Za-z0-9]{0,42}"
                   r"(?:(?:[-‐‑–_]\s*[A-Za-z0-9]{1,48})|(?:\.\d+[A-Za-z]*)){0,6}))")
_VERSION_JOIN = re.compile(r"(?<=[a-z0-9])(?:forthe|forour|for[a-z]{2,8}ing|"
                           r"is(?:used|utilized|employed)|and[A-Z]|totrain|toextract|toperform).*$", re.S)
_TAIL = re.compile(r"(?<=[A-Z0-9]{2})(?:for|with|from|on|as|and|to|in|is|are|can|model|framework|enables?|"
                   r"improves?|achieves?|performs?|uses?|provides?)(?=[a-z]|$).*$")
_PROPOSE = r"(?:(?:we|thispaper|thiswork|ourwork)(?:further|also)?(?:propose|introduce|present|design|develop)d?|(?:本文|本研究|我们)(?:提出|设计|开发|构建)了?)"
_ADOPT = r"(?:(?:we|our(?:method|model|approach|framework))(?:also|further)?(?:use|employ|adopt|utilize|apply|leverage|integrate|incorporate)(?:s|d)?|(?:我们|本文|本研究|实验)(?:使用|采用|引入|利用|选用)了?)"
_QUALIFIER = r"(?:(?:an?|the|our|novel|new|proposed|pre-?trained|一种|一个|新的|新型的?|所提出的)){0,4}"
_COMPARE = re.compile(r"(?:wecompare[ds]?[^,;，；]{0,40}(?:against|with)|compared(?:with|to)|"
                      r"baselines?(?:include|are|:)|对比(?:方法|模型)|基线(?:模型|方法)?|我们(?:对比|比较)|(?:我们|本文)与)")
_LIST = re.compile(r"baselinesand|comparativebaselines|comparisonmethods[:：]|methodsasbaselines[:：]|"
                   r"(?:baselines?|对比方法|基线模型|基线方法)(?:include|包括|包含|[:：])")
_NOUN = r"(?:model|network|algorithm|framework|method|module|encoder|模型|网络|算法|框架|方法|模块|编码器)"
_NON_METHOD = re.compile(r"(?i:.*(?:dataset|bench(?:mark)?|corpus)|(?:gpu|cpu|pdf|doi|url|api|"
                         r"rq|eq|fig(?:ure)?|table|sec|appendix|fps|rgb|nlp|ai|sota|state-of-the-art)(?:\.?\d+)*)")
_CHINESE = re.compile(r"(?:本文|我们|本研究)(?:提出|设计|开发|构建|使用|采用|引入|利用|选用)了?"
                      r"(?:一种|一个)?(?:新的|新型的?)?([\u4e00-\u9fff]{2,18}?(?:模型|网络|算法|框架|模块|编码器|机制|方法))")
_ENGLISH = re.compile(r"(?:(?:[Ww]e|[Tt]his paper) (?:propose|introduce|develop|adopt|use|design) )"
                      r"(?:(?:a|an|the|novel|new) ){0,3}((?:[A-Z][a-z-]+ ){1,5}"
                      r"(?:Model|Network|Algorithm|Framework|Module|Encoder|Method))\b")


def _declaration(verb):
    # The actual identifier may follow a spelled-out name in parentheses.
    return re.compile(verb + _QUALIFIER + r"(?:[a-z0-9\u4e00-\u9fff-]{2,75}[(（]|"
                      + _NOUN + r"(?:called|named|denotedas|称为|名为)?|[:：])?$")


_PROPOSAL = _declaration(_PROPOSE)
_USAGE = _declaration(_ADOPT)
_COMPONENT = re.compile(
    _ADOPT + r"(?:an?|the)?(?:[a-z-]{1,36})(?:model|encoder|algorithm|network|module)$|"
    r"(?:are|is|were|was)(?:extracted|encoded|processed|tokenized|computed)"
    r"(?:using|via|with|by)(?:an?|the)?(?:pre-?trained|well-?initialized)?$")
_CONTINUED_USE = re.compile(
    _ADOPT + r"(?:the)?[a-z0-9_-]{2,32}(?:(?:\([^()]{1,30}\)|\[\d+\])?(?:for[a-z]{2,12})?"
    r"(?:,and|,|、|，|和|与|及|and)(?:an?)?(?:[a-z0-9_-]{2,32})?){1,3}$")


def baseline_list(text):
    return bool(_LIST.search(text))


def method_role(prefix, suffix, listed):
    """Score contribution before implementation, baselines and incidental mentions."""
    # An earlier list item may end in a citation. It says nothing about this item.
    if listed and re.search(r"[(（]\d+[)）]$", prefix):
        return "compares", 8
    if re.search(r"(?:[,，、]|and|和|与|及)(?:an?)?$", prefix) and _CONTINUED_USE.search(prefix):
        return "uses", 9
    if re.search(r"priorstudies|earlierwork|relatedwork|et al\.|etal\.|(?:我们|本文)(?:未|不)|"
                 r"未使用|未采用|并未|仅提及|已有工作|已有研究", prefix):
        return "mentions", 1
    if re.match(r"^(?:as(?:an?|our)?(?:baseline|comparisonmethod)|作为(?:对比|基线))", suffix):
        return "compares", 8
    if _PROPOSAL.search(prefix) or re.match(r"^(?:isproposedbyus|是(?:本文|我们)提出的)", suffix):
        if "introduce" in prefix and re.match(r"^(?:\[\d|to[a-z]|\([^)]*etal\.)", suffix):
            return "uses", 10
        return "proposed", 12
    if _USAGE.search(prefix) or _COMPONENT.search(prefix) or re.match(
            r"^(?:(?:is|was)used(?:inour|byus)|用于本文)", suffix):
        return "uses", 10
    # A comparison section also describes the internals of baselines. Only
    # treat list entries themselves as baselines, never all words in the chunk.
    if listed and re.match(r"^\[\d+[]，,]", suffix):
        return "compares", 8
    comparison = list(_COMPARE.finditer(prefix))
    if comparison:
        tail = prefix[comparison[-1].end():]
        if not listed and re.search(r"\][,，]$", tail):
            return "mentions", 2
        if not tail or re.search(r"(?:[,，、:：(;；（]|and|和|与|以及|[(（]\d+[)）])$", tail):
            return "compares", 8
    return "mentions", 2


def method_candidates(text, known, datasets, metrics):
    """Yield candidate names and exact spans; determining a role needs a second step."""
    spans = {}
    for pattern in (_CHINESE, _ENGLISH):
        for m in pattern.finditer(text):
            if not re.match(r"\s*[(（]", text[m.end():]) and not re.fullmatch(
                    r"(?:一种|一个|新的|新型|通用|新的通用|全新)(?:模型|方法|算法|框架|模块|网络)", m[1]):
                spans[m.span(1)] = m[1]
    listed = baseline_list(re.sub(r"(?<=[a-z])-\s+(?=[a-z])|\s+", "", text).lower())
    for m in _NAME.finditer(text):
        raw = _TAIL.sub("", m[1])
        if re.search(r"\d", raw):
            raw = _VERSION_JOIN.sub("", raw)
        # An upper bound on the regex is not a token boundary. Skip cut
        # fragments and generic adjectives before a described component.
        if raw == m[1] and re.match(r"[A-Za-z0-9_]|\.\d|[-‐‑–][A-Za-z0-9]", text[m.start()+len(raw):]):
            continue
        name = re.sub(r"[-‐‑–]\s*", "-", re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", raw))
        if re.search(r"-(?:[Gg]uided|[Bb]ased|[Aa]ssisted|[Dd]riven|[Aa]ware)(?:[A-Z]|approach|$)", name):
            continue
        # Camel-case descriptors often run into the following noun or are
        # broken over a line. Do not classify the first half as a model.
        if re.search(r"[a-z][A-Z]", name) and (re.search(r"[a-z](?:module|method|framework|encoder)[a-z]*$", name)
                or re.match(r"\s*\n\s*[A-Z][a-zA-Z]{2,24}(?:module|method|framework|encoder)", text[m.start()+len(raw):])):
            continue
        if (len(name) < 2 or len(name) > 32 or re.match(r"^(?:This|The|Our|We|Overviewof)[A-Z]", name)
                or _NON_METHOD.fullmatch(name) or datasets.fullmatch(name) or metrics.fullmatch(name)):
            continue
        start, end = m.start(), m.start() + len(raw)
        right = text[end:end+50].strip().lower()
        if len(name) == 2 and re.search(r"(?:as|are|为)(?:the)?(?:inputs?|outputs?|features?|输入|输出)", right):
            continue
        if not re.search(r"[A-Z0-9-]", name[1:]) and not re.match(_NOUN + r"(?:\b|[\u4e00-\u9fff])", right):
            continue
        if re.match(r"^[)）]?\s*(?:dataset|benchmark|corpus|metric|数据集|基准集|语料库|评价指标)", right):
            continue
        left = re.sub(r"\s+|(?<=[a-z])-\s+(?=[a-z])", "", text[max(0, start-185):start]).lower()
        if re.search(r"(?:dataset|benchmark|corpus|metrics?|数据集|语料库|评价指标)[(（]$", left):
            continue
        role, _ = method_role(left, re.sub(r"\s+", "", right), listed)
        if role != "mentions":
            spans[(start, end)] = name
    # A lexical alias may be embedded inside a new compound such as Lite-BERT.
    # Keep the full identifier and never infer a second use from its substring.
    for m in known.finditer(text):
        if not any(a <= m.start() and m.end() <= b for a, b in spans) and not re.match(
                r"\.\d|[-‐‑–_][A-Za-z0-9]", text[m.end():]):
            spans[m.span()] = re.sub(r"-\s+", "-", m[0]).removesuffix("s")
    # Prefer the complete name over nested matches. An abbreviation declared
    # next to a long form also subsumes line-broken fragments of that name.
    covered = -1
    for span, value in sorted(spans.items(), key=lambda pair: (pair[0][0], -pair[0][1])):
        if span[0] < covered:
            continue
        covered = span[1]
        after = text[span[1]:span[1]+90]
        alias = re.match(r"[\w\s‐‑–-]{0,75}[(（]\s*([A-Z][A-Za-z0-9_-]{1,18})\s*[)）]", after)
        if alias and (span[1] + alias.start(1), span[1] + alias.end(1)) in spans:
            continue
        if re.search(r"[A-Z][A-Z0-9-]+\s*[(（]\s*$", text[max(0, span[0]-30):span[0]]):
            continue
        yield "method", value, span
