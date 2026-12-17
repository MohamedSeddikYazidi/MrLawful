"""Graph routing with fake tools: checks which path each situation takes."""
import copy

from src import config, generate
from src.graph import Tools, build_graph, run

DOC = {"article_id": "code_travail:14", "law_id": "code_travail", "article_no": "14",
       "lang": "fr", "text": "...", "rerank_score": 5.0}
WEAK = {**DOC, "rerank_score": -9.0}


def settings(**techniques) -> dict:
    cfg = copy.deepcopy(config.load())
    cfg["techniques"].update(techniques)
    cfg["graph"].update(max_rewrites=2, relevance_threshold=0.0)
    return cfg


def tools(docs=(DOC,), answers=("Oui [code_travail, art. 14].",), grounded=(True,)) -> Tools:
    answers, grounded = list(answers), list(grounded)
    return Tools(rewrite=lambda q, tried: f"rewrite {len(tried)}",
                 search=lambda q: list(docs), rerank=lambda q, c: c,
                 answer=lambda q, c, f: answers.pop(0),
                 check=lambda c, a: (grounded.pop(0), "reason"))


def test_happy_path():
    s = run(build_graph(tools(), settings()), "q")
    assert s["path"] == ["rewrite_query", "retrieve", "rerank", "grade_documents",
                         "generate", "check_grounding"]
    assert "art. 14" in s["answer"]


def test_irrelevant_docs_loop_twice_then_not_found():
    s = run(build_graph(tools(docs=(WEAK,)), settings()), "q")
    assert s["path"].count("rewrite_query") == 3          # first rewrite + 2 loops
    assert s["path"][-1] == "give_up"
    assert s["answer"] == generate.NOT_FOUND_MESSAGE
    assert s["tried_queries"] == ["rewrite 0", "rewrite 1", "rewrite 2"]


def test_ungrounded_answer_is_regenerated_once():
    t = tools(answers=("bad", "good [code_travail, art. 14]"), grounded=(False, True))
    s = run(build_graph(t, settings()), "q")
    assert s["path"].count("generate") == 2
    assert s["answer"].startswith("good")


def test_twice_ungrounded_gives_insufficient_evidence():
    t = tools(answers=("bad", "still bad"), grounded=(False, False))
    s = run(build_graph(t, settings()), "q")
    assert s["path"][-1] == "give_up"
    assert s["answer"] == generate.INSUFFICIENT_MESSAGE


def test_llm_not_found_skips_grounding_check():
    s = run(build_graph(tools(answers=(generate.NOT_FOUND_TOKEN,)), settings()), "q")
    assert s["answer"] == generate.NOT_FOUND_MESSAGE and s["path"][-1] == "check_grounding"


def test_no_rewrite_means_no_loop():
    s = run(build_graph(tools(docs=(WEAK,)), settings(query_rewrite=False)), "q")
    assert s["path"].count("rewrite_query") == 1 and s["path"][-1] == "give_up"
