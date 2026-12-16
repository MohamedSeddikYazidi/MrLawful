"""Offline tests: Arabizi, Derja expansion, retrieval fusion, metrics, citations.

Ingestion (parser, normalization, splitter, aligner, indexer) is tested in test_ingestion.py.
"""
from src.evaluation.metrics import recall_at_k, reciprocal_rank
from src.ingestion.arabic_normalize import arabizi_to_arabic, tokenize
from src.rag.answer import extract_citations
from src.retrieval.derja import expand_query
from src.retrieval.hybrid import ChunkHit, group_by_article, rrf_fuse


def test_arabizi_and_tokenize():
    assert arabizi_to_arabic("9anoun").startswith("ق")
    toks = tokenize("5edma الشغل")
    assert "شغل" in toks and "5edma" in toks and any(t.startswith("خ") for t in toks)


def test_expand_query():
    lex = {"باترون": ["مؤجر", "employeur"], "5edma": ["عمل"]}
    out = expand_query("الباترون طردني من الـ5edma", lex)
    assert "مؤجر" in out and "employeur" in out
    assert expand_query("سلام", lex) == "سلام"


def test_group_and_rrf():
    fused = rrf_fuse([["a", "b"], ["b", "c"]])
    assert max(fused, key=fused.get) == "b"
    hits = [ChunkHit("l:1:ar:0", "l:1", "l", "1", "ar", "t", 0.3),
            ChunkHit("l:1:fr:0", "l:1", "l", "1", "fr", "t", 0.5),
            ChunkHit("l:2:ar:0", "l:2", "l", "2", "ar", "t", 0.4)]
    res = group_by_article(hits)
    assert [r.article_id for r in res] == ["l:1", "l:2"] and len(res[0].evidence) == 2


def test_metrics_dedupe_articles():
    ranked = ["l:1", "l:1", "l:2", "l:3"]
    assert recall_at_k(ranked, ["l:2"], 2) == 1.0
    assert reciprocal_rank(ranked, ["l:3"]) == 1 / 3


def test_extract_citations():
    ans = "ممنوع [code_statut_personnel, الفصل 18] و [code_travail, Article 14 bis] [code_statut_personnel, 18]"
    assert extract_citations(ans) == ["code_statut_personnel:18", "code_travail:14 bis"]
