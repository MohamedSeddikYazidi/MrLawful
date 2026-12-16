"""Offline test of run_eval: retrieval metrics per mode/group and not_in_corpus abstention (stub LLM)."""
from src.evaluation import run_eval
from src.rag import answer as rag
from src.retrieval.hybrid import ArticleResult
from tests.test_rag import retriever  # noqa: F401 - pytest fixture

QUESTIONS = [
    {"id": "q1", "question": "contrat de travail convention", "language": "fr", "type": "simple",
     "relevant_articles": ["code_travail:6"]},
    {"id": "q2", "question": "عقد الشغل", "language": "derja", "type": "cross_lingual",
     "relevant_articles": ["code_travail:6"]},
]
NIC = [{"id": "n1", "question": "Quel est le prix du pain ?", "language": "fr", "type": "not_in_corpus",
        "relevant_articles": []},
       {"id": "n2", "question": "9adech soum el khobz?", "language": "derja", "type": "not_in_corpus",
        "relevant_articles": []}]


def test_article_ranking_counts_either_language_version():
    r = ArticleResult("c:8", "c", "8", 1.0)
    r.evidence = []
    assert run_eval.article_ranking([r], {"c:8"}) == ["c:8"]
    from src.retrieval.hybrid import ChunkHit
    r.evidence = [ChunkHit("c:7:fr", "c:7", "c", "7", "fr", "t", 1.0)]
    assert run_eval.article_ranking([r], {"c:7"}) == ["c:7"]     # FR numbering is gold


def test_evaluate_all_modes_and_groups(retriever):  # noqa: F811
    res = {m: run_eval.evaluate(retriever, QUESTIONS, m) for m in run_eval.MODE_ORDER}
    for m, r in res.items():
        assert set(r["overall"]) == {"Recall@1", "Recall@5", "MRR", "n"} and r["overall"]["n"] == 2
        assert set(r["by_language"]) == {"fr", "derja"}
        assert set(r["by_type"]) == {"simple", "cross_lingual"}
    assert res["bm25"]["by_language"]["fr"]["Recall@1"] == 1.0
    md = run_eval.to_markdown("t", res, None, 2, True)
    assert "| vector |" in md and "| bm25 |" in md and "| hybrid |" in md
    assert "## Retrieval by language" in md and "| derja |" in md and "Skipped" in md


def test_abstention_rate(retriever, monkeypatch):  # noqa: F811
    # Stub LLM: abstains on the French question, hallucinates an answer on the Derja one.
    def fake(prompt, json_mode=False):
        return "NOT_FOUND" if "pain" in prompt else "El khobz b 200 millim [code_travail, art. 6]."

    monkeypatch.setattr(rag.llm_client, "generate", fake)
    ab = run_eval.evaluate_abstention(retriever, NIC)
    assert ab["overall"] == {"not_found_rate": 0.5, "n": 2, "errors": 0}
    assert ab["by_language"]["fr"]["not_found_rate"] == 1.0
    assert ab["by_language"]["derja"]["not_found_rate"] == 0.0
    md = run_eval.to_markdown("t", {}, ab, 0, True)
    assert "| overall | 0.5 | 2 | 0 |" in md and "`n2`" in md and "code_travail:6" in md


def test_abstention_reports_llm_errors(retriever, monkeypatch):  # noqa: F811
    def boom(prompt, json_mode=False):
        raise RuntimeError("no key")

    monkeypatch.setattr(rag.llm_client, "generate", boom)
    ab = run_eval.evaluate_abstention(retriever, NIC[:1])
    assert ab["overall"] == {"not_found_rate": None, "n": 0, "errors": 1}
