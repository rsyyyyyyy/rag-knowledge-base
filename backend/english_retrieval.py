"""Local models used only by the experimental child index."""
from functools import lru_cache
import re


class EnglishEmbedding:
    @staticmethod
    @lru_cache(maxsize=1)
    def model():
        from fastembed import TextEmbedding
        return TextEmbedding(model_name="BAAI/bge-small-en-v1.5", threads=4)

    def __call__(self, texts):
        return list(self.model().embed(texts))

    def embed_query(self, texts):
        return list(self.model().query_embed(texts))


@lru_cache(maxsize=1)
def translation_model():
    from pathlib import Path
    import ctranslate2
    import sentencepiece as sp
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(
        "gaudi/opus-mt-zh-en-ctranslate2",
        revision="05d8fc158397bae0c65b8d46c858b6c18e094c12",
        allow_patterns=["model.bin", "config.json", "shared_vocabulary.json", "*.spm"],
    ))
    return (ctranslate2.Translator(str(root), device="cpu", compute_type="int8", intra_threads=2),
            sp.SentencePieceProcessor(model_proto=(root / "source.spm").read_bytes()),
            sp.SentencePieceProcessor(model_proto=(root / "target.spm").read_bytes()))


@lru_cache(maxsize=128)
def translate_query(question):
    if not re.search(r"[\u3400-\u9fff]", question):
        return question
    translator, source, target = translation_model()
    # Preserve compound technical names before translation.
    prepared = question.replace("特征记忆", "Feature Memory")
    pieces = source.encode(prepared, out_type=str)
    # The Marian conversion does not append the end-of-source token.
    result = translator.translate_batch(
        [pieces[:480] + ["</s>"]], beam_size=4, max_decoding_length=256,
        no_repeat_ngram_size=4,
    )
    english = target.decode(result[0].hypotheses[0]).strip()
    if not re.search("[a-zA-Z]", english):
        raise ValueError("No English translation")
    # Expand technical terms that general-purpose translation can paraphrase away.
    glossary = {
        "标注者": "annotator", "标注员": "annotator", "标注一致性": "inter-annotator agreement",
        "一致率": "agreement", "特征": "feature", "轨迹": "trajectory",
        "消融": "ablation", "召回率": "recall", "精确率": "precision",
        "基准": "benchmark", "重排序": "reranking", "微调": "fine-tuning",
    }
    terms = [en for zh, en in glossary.items() if zh in question]
    if "标注" in question and ("一致性" in question or "一致率" in question):
        terms.insert(0, "inter-annotator agreement")
    terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_.+-]*", prepared))
    for term in terms:
        if term.casefold() not in english.casefold():
            english += " " + term
    return english


@lru_cache(maxsize=1)
def reranker_model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2", threads=4)


def rerank_children(query, hits):
    """Score question and passage jointly. Scores are logits, not confidence."""
    passages = [f"{hit['section_title']}\n{hit['content']}" for hit in hits]
    return list(reranker_model().rerank(query, passages, batch_size=8))
