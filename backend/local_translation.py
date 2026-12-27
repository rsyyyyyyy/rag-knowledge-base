"""Optional offline translation for workbench evidence. Never download on a request."""
import json
import logging
import re
import unicodedata
from functools import lru_cache
from threading import Lock

from install_translation import MODEL_DIR
from claim_checks import compact as folded, directions, has_term, supported, version_conflict, wrong_version

logger = logging.getLogger(__name__)
_lock = Lock()


def chinese(text):
    count = len(re.findall(r"[\u3400-\u9fff]", text))
    prose = sum(len(w) for w in re.findall(r"[A-Za-z]{3,}", text) if not w.isupper())
    return count > 0 and prose <= max(16, count * 3)


def readable(text):
    """Repair glued PDF words only for reading. Never change the source or coordinates."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    names = re.findall(r"[A-Z]{1,4}[a-z]{1,6}[A-Z][a-z]{1,8}\d+(?:\.\d+)?", text)
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    text = re.sub(r"([A-Z]{2,})(?=[a-z]{2})", r"\1 ", text)
    text = re.sub(r"(?<=[,;:!?])(?=[A-Za-z])|(?<=[.])(?=[A-Z])", " ", text)
    text = re.sub(r"(?<=[a-z])(?=\d)|(?<=[\d%])(?=[a-z])", " ", text)
    text = re.sub(r"\bpointson\b", "points on", text)
    try:
        import wordninja
    except ImportError:
        return " ".join(text.split())

    def words(match):
        word = match[0]
        if word.isupper():
            return word
        split = wordninja.split(word)
        return " ".join(split) if "".join(split) == word else word
    text = " ".join(re.sub(r"[A-Za-z]{9,}", words, text).split())
    # Keep mixed-case dataset identifiers including their version together.
    for name in names:
        text = re.sub(r"\s*".join(map(re.escape, name)), name, text)
    for phrase in ("multi modal", "non verbal", "orthogonal ly", "log it", "general is es"):
        text = re.sub(r"\b" + phrase + r"\b", phrase.replace(" ", ""), text)
    return text


@lru_cache(maxsize=1)
def _load():
    if not (MODEL_DIR / "decoder_model_merged_quantized.onnx").is_file():
        return None
    import onnxruntime as ort
    from tokenizers import Tokenizer
    data = json.loads((MODEL_DIR / "tokenizer.json").read_text(encoding="utf8"))
    # This Marian conversion has no precompiled SentencePiece normalizer.
    data["normalizer"] = {"type": "NFKC"}
    data["model"]["unk_id"] = 1
    tokenizer = Tokenizer.from_str(json.dumps(data))
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1

    def session(name):
        return ort.InferenceSession(str(MODEL_DIR / name), sess_options=options, providers=["CPUExecutionProvider"])
    return tokenizer, config, session("encoder_model_quantized.onnx"), session("decoder_model_merged_quantized.onnx")


@lru_cache(maxsize=128)
def _decode(text):
    model = _load()
    if model is None:
        return ""
    import numpy as np
    tokenizer, config, encoder, decoder = model
    ids = [tokenizer.token_to_id(">>cmn_Hans<<"), *tokenizer.encode(text).ids]
    if len(ids) > config["max_length"]:
        return ""
    inputs = np.array([ids], dtype=np.int64)
    mask = np.ones_like(inputs)
    hidden, = encoder.run(None, {"input_ids": inputs, "attention_mask": mask})
    heads = config["decoder_attention_heads"]
    empty = np.empty((1, heads, 0, config["d_model"] // heads), dtype=np.float32)
    feeds = {x.name: empty for x in decoder.get_inputs() if x.name.startswith("past_key_values.")}
    feeds.update(encoder_hidden_states=hidden, encoder_attention_mask=mask)
    keys = [x.name.replace("present.", "past_key_values.") for x in decoder.get_outputs()[1:]]
    start = token = config["decoder_start_token_id"]
    output = []
    for _ in range(min(180, 30 + 3 * len(ids))):
        feeds.update(input_ids=np.array([[token]], dtype=np.int64), use_cache_branch=np.array([bool(output)]))
        logits, *cache = decoder.run(None, feeds)
        token = int(logits[0, -1, :start].argmax())
        if token == config["eos_token_id"]:
            return tokenizer.decode(output, skip_special_tokens=True).strip()
        output.append(token)
        # The merged decoder returns empty encoder keys on subsequent steps.
        feeds.update({key: value for key, value in zip(keys, cache) if value.size})
    return ""


def translate(text):
    """A failed, repetitive or numerically inconsistent translation is never a citation."""
    if chinese(text):
        return " ".join(text.split())
    try:
        with _lock:
            translated = _decode(readable(text))
    except Exception as error:
        logger.warning("Offline translation unavailable (%s)", type(error).__name__)
        return ""
    def numbers(value):
        return sorted(re.findall(r"\d+(?:\.\d+)?%?", re.sub(r"(?<=\d),(?=\d{3}\b)|\s+(?=%)", "", value)))
    if (not chinese(translated) or numbers(translated) != numbers(text)
            or not supported(translated, [text], strict=True)
            or re.search(r"(.{2,12})\1{2,}", translated) or "#evidence-" in translated):
        return ""
    return translated


_METRIC = r"WF1|F1|ACC(?:URACY)?|AUC|BLEU|RMSE|MAE|PRECISION|RECALL|WER|MAP|WP"
_VALUE = r"\d+(?:\.\d+)?"


def _metrics(text):
    """Read explicit metric/value pairs, preserving the paper's units."""
    clean = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])|\s", "", text)
    context = directions(text)
    if "neg" in context or {"up", "down"} <= context:
        return ""
    scores = re.findall(rf"({_METRIC})(?:of|is|=|:|reaches)({_VALUE}%?)", clean, re.I)
    changes = re.findall(rf"({_VALUE})(percentagepoints?|points?)on({_METRIC})", clean, re.I)
    changes += [(v, u, m) for m, v, u in re.findall(
        rf"({_METRIC})by({_VALUE})(percentagepoints?|points?)", clean, re.I)]
    aliases = {"ACCURACY": "准确率", "ACC": "准确率（ACC）", "PRECISION": "精确率", "RECALL": "召回率"}
    def label(name):
        return aliases.get(name.upper(), name.upper())
    parts = []
    if scores:
        parts.append("，".join(f"{label(m)}为 {value}" for m, value in scores))
        gains = re.search(rf"(?:outperforming|surpassing)[a-zA-Z-]{{1,70}}by({_VALUE}%)and({_VALUE}%),respectively", clean, re.I)
        if len(scores) == 2 and gains:
            parts.append(f"相较文中对照方法，两项指标分别提升 {gains[1]} 和 {gains[2]}")
    if changes:
        direction = "提升" if "up" in context else "下降" if "down" in context else "差值为"
        for value, raw_unit, metric in changes:
            unit = "个百分点" if raw_unit.lower().startswith("percentage") else "点"
            parts.append(f"{label(metric)}{direction} {value} {unit}")
    return "。".join(parts) + "。" if parts else ""


def _technical_clause(text):
    """Render explicit geometric operations separately from general-language translation."""
    match = re.search(r"\s+decomposed orthogonally (?:against|along|relative to) (?:the )?"
                      r"(?:(text|image|audio|video|class)[ -])?logits? direction[.]?$", text, re.I)
    if not match:
        return text, ""
    modality = {"text": "文本", "image": "图像", "audio": "音频", "video": "视频", "class": "类别"}
    name = modality.get((match[1] or "").lower(), "")
    return text[:match.start()] + ".", f"以{name} logit（分类得分）方向为参照进行正交分解。"


def describe(excerpt, label, topic):
    """Return a Chinese reading aid, not a replacement for the linked original."""
    candidates = re.findall(r"[A-Za-z][A-Za-z0-9.-]{1,}(?:\s+\d+\.\d+)?", topic)
    if version_conflict(excerpt, topic) or any(wrong_version(excerpt, n) for n in candidates):
        return "选段涉及其他版本，未将其数值归入当前主题，请查看原句。"
    if chinese(excerpt):
        return " ".join(excerpt.split())
    compact = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])|\s", "", excerpt)
    names = [name for name in candidates if has_term(folded(excerpt), name)]
    subject = "、".join(dict.fromkeys(names))
    if "数据" in label and subject and "neg" not in directions(excerpt):
        count = r"(\d{1,3}(?:,\d{3})+|\d+)"
        sample = re.search(count + r"samplesannotatedwith(\d+)", compact, re.I)
        split = re.search(rf"{count},{count},and{count}samplesfortraining,validation,andtesting", compact, re.I)
        if sample and split and sum(int(n.replace(",", "")) for n in split.groups()) == int(sample[1].replace(",", "")):
            return (f"{subject} 含 {sample[1]} 个样本、{sample[2]} 类标签。"
                    f"训练、验证和测试集分别有 {split[1]}、{split[2]} 和 {split[3]} 个样本。")
        if "benchmark" in compact.lower() or "dataset" in compact.lower():
            return f"原文涉及 {subject}，具体用途和数据划分请核对原句。"
    metrics = _metrics(excerpt)
    if metrics:
        return (f"原文涉及 {subject}。 " if subject else "") + metrics
    # Do not let general-purpose translation expand acronyms into unrelated
    # entities. Paper identifiers remain visible in the heading and the quote.
    raw = re.sub(r"^(?:\d+(?:\.\d+)*\s*(?:methodology|method|overview|conclusion)\s*)+|^[•\s]+", "", excerpt, flags=re.I)
    clean = readable(raw)

    clean = re.sub(r"\s*\((?:Figure|Fig\.?)\s*\d+\)|,\s*as illustrated in Figure\s*\d+", "", clean, flags=re.I)
    clean = re.sub(r"\bSection \d+(?:\.\d+)*\s*", "", clean)
    clean = re.sub(r"^These findings point to future research that captures ", "Future work should capture ",
                   clean, flags=re.I)
    clean = clean.replace("for discriminating", "to distinguish")
    clean, operation = _technical_clause(clean)
    rendered = translate(clean)
    if rendered:
        if re.search(r"\blogits?\b", clean, re.I):
            rendered = rendered.replace("登录", "logit").replace("登陆", "logit")
        for old, new in (("多式联运", "多模态"), ("多模式", "多模态"), ("地物提取", "特征提取"),
                         ("损失功能", "损失函数"), ("培训阶段", "训练阶段"), ("拟议方法", "该方法"),
                         ("培训框架", "训练框架"), ("意图确认", "意图识别"), ("案文", "文本"),
                         ("分类频道", "分类通道"), ("文本频道", "文本通道"), ("深刻推理", "深度推理"),
                         ("意向确认", "意图识别"), ("文字频道", "文本通道"), ("多式校正", "多模态校正"),
                         ("主要的预测渠道", "主要预测通道"), ("非文字性特征", "非文本特征"),
                         ("今后的工作应反映", "后续工作应捕捉"), ("以文字为主", "以文本为主")):
            rendered = rendered.replace(old, new)
        if "dual-pathway" in clean.lower():
            rendered = rendered.replace("双向推理模式", "双路径推理模块")
        if "future research" in clean.lower():
            rendered = "后续研究方向 · " + rendered
        rendered = re.sub(r"(?<!\d),\s*|,\s*(?!\d)", "，", rendered).replace(";", "；")
        return rendered + operation
    keywords = [cn for en, cn in (("multimodal", "多模态"), ("classification", "分类"),
                ("recognition", "识别"), ("reasoning", "推理"), ("training", "训练"),
                ("evaluation", "评估"), ("dataset", "数据集"), ("baseline", "基线"),
                ("accuracy", "准确率"), ("ablation", "消融实验")) if en in compact.lower()]
    terms = ([subject] if subject else []) + keywords[:4]
    return ("原文涉及" + "、".join(terms) + "。" if terms else "") + "未能可靠翻译，请点击引用查看原句。"
