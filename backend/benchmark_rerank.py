"""Compare the same experiment-only RRF candidates before/after local reranking."""
import json
import os
from time import perf_counter

from run_experiment import ROOT, environment


CASES = [
    ("AgentProcessBench.pdf", "标注者之间的一致率是多少？"),
    ("AgentProcessBench.pdf", "这个基准标注了多少条轨迹、多少个步骤？"),
    ("AgentAuditor.pdf", "特征记忆是如何构建的？"),
    (None, "哪些论文讨论了标注者之间的一致性？"),
    (None, "SWE-bench-Live 首次发布包含多少个任务，来自多少个代码仓库？"),
    ("SkillCoach.pdf", "SkillCoach 从哪四个维度评估技能使用？"),
    ("Multi-Agent-as-Judge.pdf", "MAJ-EVAL 在哪两个领域进行了实验？"),
    (None, "DevAI 包含多少个开发任务和多少条用户需求？"),
    ("MAS-ProVe.pdf", "MAS-ProVe 比较了哪三种验证方法？"),
    ("A Survey on Evaluation of LLM-based Agents.pdf", "综述指出智能体评估还存在哪些研究空白？"),
]


def compare(index, active, docs, question):
    capture = {}
    scorer = index.rerank

    def timed(query, hits):
        start = perf_counter()
        scores = scorer(query, hits)
        capture["ms"] = round((perf_counter() - start) * 1000)
        capture["candidates"] = [
            dict(h, filename=docs[h["document_id"]]["filename"], rerank_score=float(score))
            for h, score in zip(hits, scores, strict=True)
        ]
        return scores

    before = index.search(question, active, 3, use_rerank=False)
    try:
        index.rerank = timed
        after = index.search(question, active, 3)
    finally:
        index.rerank = scorer
    if not after or not all("rerank_score" in h for h in after):
        raise RuntimeError("Missing reranker output")
    if [h["child_id"] for h in before] != [h["child_id"] for h in capture["candidates"][:3]]:
        raise RuntimeError("Baseline candidates changed")
    for h in before + after:
        h["filename"] = docs[h["document_id"]]["filename"]
    return dict(query=question, english=after[0]["retrieval_query"], before=before, after=after, **capture)


def main():
    os.environ.update(environment(ROOT), HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      RAG_AUTO_PROFILE="0", RAG_CHILD_RERANK="1")
    import app
    if app.DATA_DIR != ROOT / "data" or app.CHROMA_DIR != ROOT / "chroma":
        raise RuntimeError("Unexpected storage location")
    service = app.knowledge_search
    docs = service._documents(app.KnowledgeScope())
    index = app.ingestion.child_index
    if not index.collection.count():
        raise RuntimeError("Prepare the experiment index and cache models first")
    results = []
    for filename, question in CASES:
        selected = {k: d for k, d in docs.items() if not filename or d["filename"] == filename}
        if filename and len(selected) != 1:
            raise ValueError(f"Expected one document named {filename}")
        result = compare(index, service._active(selected), selected, question)
        results.append(dict(scope=filename or "全库", **result))
        print(question, result["ms"], [h["rrf_rank"] for h in result["after"]])
    (ROOT / "rerank-benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
