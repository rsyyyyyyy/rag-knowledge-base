"""Conservative checks on evidence and claims, independent of provider and subject.

Passing a check is not semantic entailment. Ambiguous prose always requires review.
"""
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, DecimalException
import re
import unicodedata


def compact(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])|[\s\u00ad\x02]", "", text)


# Do not collapse e.g. Trial, Trial-2, Trial2.1 and Trial2.10. Text layers often
# glue a name to a preposition, so require boundaries around version components.
_VERSION = r"(?:[-_.]?(?:ver(?:sion)?|v)?\d+(?:[._-]\d+)*)"
def has_term(text, term):
    name = compact(term)
    if not name:
        return False
    return bool(re.search(re.escape(name) + rf"(?!{_VERSION})", text))


def wrong_version(text, name):
    return bool(re.search(re.escape(compact(name)) + _VERSION, compact(text)))


def version_conflict(text, topic):
    """A named version may not be silently replaced by a different one."""
    folded = compact(text)
    for name in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{1,}(?:\s+\d+(?:\.\d+)*)?", topic):
        token = compact(name).rstrip(".")
        root = re.sub(_VERSION + "$", "", token)
        if (len(root) < 2 or _METRIC.fullmatch(root) or
                root in {"table", "fig", "figure", "section", "page", "was", "is", "model", "set", "of", "by", "the", "and", "test", "data", "value"}):
            continue
        if root in folded and not has_term(folded, token) and (
                token != root or wrong_version(folded, token)):
            return True
    return False


# Canonical names, never conversion factors. Unit changes need explicit review.
_UNITS = {
    "pp": r"percentage\s*points?|个百分点|百分点|p\.p\.",
    "pt": r"points?|分(?!钟)|点", "%": r"%|percent(?!age)",
    "ms": r"milliseconds?|毫秒|ms", "s": r"seconds?|secs?|秒|s",
    "min": r"minutes?|分钟|min", "h": r"hours?|小时|h",
    "kg": r"kilograms?|公斤|千克|kg", "mg": r"milligrams?|毫克|mg", "g": r"grams?|克|g",
    "km": r"kilometers?|千米|公里|km", "cm": r"centimeters?|厘米|cm",
    "mm": r"millimeters?|毫米|mm", "m": r"meters?|米|m",
    "ml": r"milliliters?|毫升|ml", "l": r"liters?|升|l",
    "mb": "mb", "gb": "gb", "kb": "kb", "hz": "hz", "khz": "khz", "mhz": "mhz",
    "w": "watts?|瓦|w", "kw": "kw|千瓦", "kwh": "kwh|千瓦时", "celsius": r"°c|摄氏度",
}
_UNIT = re.compile(r"\s*(?:" + "|".join(
    f"(?P<u{i}>{p})" for i, p in enumerate(_UNITS.values())) + r")(?!(?<=[a-z])[a-z])", re.I)
_METRICS = {
    "precision": r"precision|精确率|查准率", "recall": r"recall|召回率|查全率",
    "acc": r"accuracy|准确率|正确率|acc(?![a-z]|uracy)", "wf1": r"weighted[\s-]*f1|wf1|加权f1",
    "f1": r"f[- ]?1", "auc": r"auc", "rmse": r"rmse|均方根误差", "mse": r"mse|均方误差",
    "mae": r"mae|平均绝对误差", "bleu": "bleu", "latency": r"latency|耗时|时延|延迟",
    "loss": r"loss|损失", "sensitivity": r"sensitivity|灵敏度", "specificity": r"specificity|特异度",
    "temperature": r"temperature|温度", "cost": r"cost|成本",
}
_METRIC = re.compile("|".join(f"(?P<{m}>{p})" for m, p in _METRICS.items()), re.I)
_UP = r"上升|增长|增加|增加了|提升|提高|改善|升高|优于|超过|领先|increas|improv|outperform|surpass|(?<![a-z])gain|grew|higher"
_DOWN = r"下降|降低|减少|下滑|减小|低于|劣于|落后|恶化|declin|decreas|reduc|lower|dropped|drop|lost|fell|worse"
_NEG = r"并未|没有|未能|(?<!尚)未(?=使用|采用|达到|优于|证明|测试|进行|验证|提高|提升)|不(?:是|能|优于|支持|显著|满足|使用)|\b(?:no|not|never|without|neither|cannot)\b|n['’]t\b|not(?:outperform|improv)"
_DIRECTION = re.compile(f"(?P<neg>{_NEG})|(?P<up>{_UP})|(?P<down>{_DOWN})", re.I)
_NUMBER = re.compile(r"(?<![0-9.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_BREAK = re.compile(r"[\n。；;!?！？]|(?<!\d)\.(?=\s|$)|\.(?!\d)(?=\s|$)")
_REFERENCE = re.compile(r"\[\d+\](?:\(#evidence-\d+\))?|【(?:证据)?\d+】")
_SPLIT = re.compile(r"(?P<train>训练集|training set)|(?P<test>测试集|test set)|(?P<val>验证集|validation set)", re.I)


def _prepare(text):
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("\x02", "")
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    text = re.sub(r"(?<=\d)\s+(?=%)", "", text)
    # PDF words such as ACCof60.2% and 3percentagepoints.
    text = re.sub(r"(?i)(acc|auc|f1|recall|precision)(of|is|by)(?=\d)", r"\1 \2 ", text)
    text = re.sub(r"(?i)(points?)(?=on[A-Z])", r"\1 ", text)
    # Spaced version tokens in prose are still identifiers. Do not join
    # "accuracy 3.4%" or an unknown measured quantity to a metric name.
    text = re.sub(r"\b([A-Za-z]*[A-Z][a-zA-Z]{2,})\s+(\d+\.\d+)(?![\d%])",
                  lambda m: m[0] if _METRIC.fullmatch(m[1]) or _UNIT.match(text[m.end():])
                  else m[1] + m[2], text)
    return _REFERENCE.sub("", text)


def directions(text):
    return {m.lastgroup for m in _DIRECTION.finditer(text)}


@dataclass(frozen=True)
class Measurement:
    value: Decimal
    unit: str
    metric: str
    trend: str
    partition: str
    clause: str


def _nearest(pattern, before, after):
    prev = list(pattern.finditer(before[-55:]))
    if prev:
        return prev[-1].lastgroup
    following = pattern.match(after.lstrip())
    return following.lastgroup if following else ""


def _measurement_clauses(text):
    # Keep introductory phrases ("On set X, ...") with their first value.
    # After a measured value a comma can introduce another method, partition,
    # or metric. Do not let its number inherit the previous subject.
    for sentence in _BREAK.split(_prepare(text)):
        pieces = re.split(r"[,，、]", sentence)
        pending = []
        measured = False
        for piece in pieces:
            if measured:
                yield ",".join(pending)
                pending = []
            pending.append(piece)
            measured = any(
                not re.search(r"[a-zA-Z]", piece[max(0, m.start()-1):m.start()]) or _UNIT.match(piece, m.end())
                for m in _NUMBER.finditer(piece))
        if pending:
            yield ",".join(pending)


def measurements(text):
    for clause in _measurement_clauses(text):
        for match in _NUMBER.finditer(clause):
            before, after = clause[:match.start()], clause[match.end():]
            unit_match = _UNIT.match(after)
            unit = tuple(_UNITS)[int(unit_match.lastgroup[1:])] if unit_match else ""
            if compound := _UNKNOWN_UNIT.match(after):
                unit = compound[1]
            # Section identifiers, model versions, acronyms (F1) and figure labels
            # are not experimental values. Do retain decimals in glued PDF prose.
            if not unit and (re.search(r"(?i)(?:fig(?:ure)?|table|图|表|第|公式|式|章节)\s*$", before)
                             or (re.search("[A-Za-z]$", before)
                                 and ("." not in match[0] or re.search(r"[A-Z][a-zA-Z_-]*$", before)))):
                continue
            if len(match[0]) > 48:
                raise ValueError("number too long")
            value = Decimal(match[0])
            if not value.is_finite() or abs(value.adjusted()) > 100:
                raise ValueError("value out of supported range")
            context = re.split(r"[,，、]", before)[-1]
            metric = _nearest(_METRIC, context, after)
            if unit_match:
                suffix = after[unit_match.end():]
                post = re.match(r"\s*(?:on|in|的)\s*", suffix, re.I)
                if post and (name := _METRIC.match(suffix[post.end():])):
                    metric = name.lastgroup
            trend = _nearest(_DIRECTION, context, "")
            yield Measurement(value, unit, metric, trend, _nearest(_SPLIT, before, after), clause)


def _compatible(fact, origin, strict=False):
    if fact.value != origin.value or fact.unit != origin.unit:
        return False
    if fact.metric and origin.metric and fact.metric != origin.metric:
        return False
    if strict and (fact.metric != origin.metric or fact.trend != origin.trend):
        return False
    if (fact.partition or strict) and fact.partition != origin.partition:
        return False
    if fact.trend and origin.trend and fact.trend != origin.trend:
        return False
    return True


_IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]*")
_UNKNOWN_UNIT = re.compile(r"\s*([a-zA-ZμΩ°]+(?:[/·][a-zA-ZμΩ°]+)+)")


def _entities(clause):
    """Only high-signal acronyms, mixed-case IDs and explicitly named subjects."""
    for token in _IDENTIFIER.finditer(clause):
        name = token[0].rstrip(".-")
        if _METRIC.fullmatch(name):
            continue
        prefix = clause[max(0, token.start()-18):token.start()]
        named = re.search(r"(?:模型|方法|数据集|基线|对照组|基准|样本|算法)\s*$", prefix) or (
            name[0].isupper() and re.search(r"\b(?:model|method|dataset|baseline|algorithm|group)\s+$", prefix, re.I))
        if named or (len(name) >= 2 and not _UNIT.fullmatch(name)
                     and re.search("[a-z][A-Z]|[A-Z].*[A-Z]|[a-zA-Z][0-9]", name)):
            yield compact(name)


def _matches_context(fact, origin, names):
    """Require one and the same occurrence to support all parts of the claim."""
    if not _compatible(fact, origin):
        return False
    if fact.metric and not origin.metric:
        # A suffix such as 'on ACC' may follow the value. Ambiguous columns
        # or metrics in a different sentence cannot supply a missing label.
        if {k.lastgroup for k in _METRIC.finditer(origin.clause)} != {fact.metric}:
            return False
    if fact.trend and fact.trend not in directions(origin.clause):
        return False
    if "neg" in directions(origin.clause) and "neg" not in directions(fact.clause):
        return False
    folded = compact(origin.clause)
    for name in names:
        if len(name) < 3:
            if not re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", origin.clause, re.I):
                return False
        elif not has_term(folded, name):
            return False
    return not version_conflict(origin.clause, fact.clause)


def supported(text, sources, *, topic="", strict=False):
    """Check each measurement against one source clause, never union units or metrics."""
    try:
        facts = list(measurements(text))
        evidence = "\n".join(sources)
        if not text.strip() or not evidence.strip():
            return False
        available = [m for src in sources for m in measurements(src)]
        by_value = defaultdict(list)
        for m in available:
            by_value[m.value, m.unit].append(m)
        if strict:
            return (len(available) == len(facts)
                    and directions(text) == directions(evidence)
                    and all(_compatible(a, b, True) and set(_entities(a.clause)) == set(_entities(b.clause))
                            for a, b in zip(facts, available)))
        if facts and topic and (version_conflict(text, topic) or version_conflict(evidence, topic)):
            return False
        for fact in facts:
            names = set(_entities(fact.clause))
            if not any(_matches_context(fact, origin, names)
                       for origin in by_value[fact.value, fact.unit]):
                return False
        claim_direction, original_direction = directions(text), directions(evidence)
        if not claim_direction <= original_direction:
            return False
        if "neg" in original_direction and "neg" not in claim_direction and (
                claim_direction or re.search("使用|采用|获得|成功|有效|证明|证实|显著|used|achieved|significant", text, re.I)):
            return False
        if re.search("优于|胜过|outperform|surpass", text, re.I) and not re.search(
                "优于|胜过|outperform|surpass|better than|exceed", evidence, re.I):
            return False
        return True
    except (DecimalException, ValueError, OverflowError):
        return False


def preserves_edit(original, revised):
    # Keep explicit and bare references in order and bind numerical context to each.
    before = _REFERENCE.findall(original)
    if before != _REFERENCE.findall(revised):
        return False
    return all(supported(new, [old], strict=True) if old.strip() and new.strip() else
               not old.strip() and not new.strip()
               for old, new in zip(_REFERENCE.split(original), _REFERENCE.split(revised)))
