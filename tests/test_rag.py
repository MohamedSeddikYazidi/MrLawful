"""Offline tests for the citizen RAG: language detection, filters, AR/FR merging, answer format.

The LLM is replaced by a stub (monkeypatch), the embedder by a hash-based fake: no network.
"""
from __future__ import annotations

import pytest

from src.rag import answer as rag
from src.rag.language import detect_language
from src.retrieval.hybrid import ChunkHit, group_by_article
from tests.test_ingestion import FakeEmbedder, _aligned_samples


# --- language detection ------------------------------------------------------------------------

@pytest.mark.parametrize("question, expected", [
    ("Est-ce que mon employeur peut me licencier sans préavis ?", "fr"),
    ("Combien de jours de congé payé ai-je par an ?", "fr"),
    ("هل يحق للمؤجر طرد العامل دون سابق إعلام؟", "ar"),
    ("ما هي مدة العطلة السنوية خالصة الأجر؟", "ar"),
    ("شنوة حقي كي يطردني الباترون؟", "derja_ar"),
    ("مرتي تنجم تطلب الطلاق؟", "derja_ar"),
    ("الباترون ماخلصنيش الشهرية", "derja_ar"),
    ("nejem nekhdem bla contrat?", "derja_latn"),
    ("chnowa el 7a9 mte3i ki ya5ouli el patron el conge?", "derja_latn"),
    ("patron mte3i ma5alsounich 3 chhour", "derja_latn"),
    ("Can my employer fire me without notice?", "en"),
])
def test_detect_language(question, expected):
    assert detect_language(question) == expected


# --- merging by aligned_id ---------------------------------------------------------------------

def test_group_merges_by_aligned_id_even_with_different_numbers():
    # The FR article is numbered 7 and the AR one 8, but the aligner linked them.
    hits = [ChunkHit("c:7:fr", "c:7", "c", "7", "fr", "t", 0.5, aligned_id="c:8:ar"),
            ChunkHit("c:8:ar", "c:8", "c", "8", "ar", "t", 0.3, aligned_id="c:7:fr"),
            ChunkHit("c:2:ar", "c:2", "c", "2", "ar", "t", 0.4)]
    res = group_by_article(hits)
    assert [r.article_id for r in res] == ["c:8", "c:2"]      # identified by the Arabic version
    assert res[0].article_ids == {"c:7", "c:8"} and res[0].score == 0.5


# --- retrieval filters + translations ----------------------------------------------------------

@pytest.fixture
def retriever(tmp_path):
    from src.ingestion.indexer import LawIndex
    from src.retrieval.hybrid import HybridRetriever

    index = LawIndex(chroma_dir=tmp_path / "chroma", bm25_dir=tmp_path / "bm25", embedder=FakeEmbedder())
    ar, fr = _aligned_samples()
    index.replace_code("code_travail", "ar", ar, version_date="2024-01-01")
    index.replace_code("code_travail", "fr", fr, version_date="2024-01-01")
    index.rebuild_bm25("ar")
    index.rebuild_bm25("fr")
    _warm_up(index)
    return HybridRetriever(index, bm25_dir=index.bm25_dir, expand=False)


def _warm_up(index, tries: int = 50) -> None:
    """Chroma sometimes raises "Nothing found on disk" when a brand-new on-disk HNSW segment is
    queried right after a small insert; retry until the segment is readable (test-only issue)."""
    import time

    for col in index.collections.values():
        for _ in range(tries):
            try:
                col.query(query_embeddings=[[0.5] * 8], n_results=1)
                break
            except Exception as exc:  # noqa: BLE001 - chromadb.errors.InternalError
                if "Nothing found on disk" not in str(exc):
                    raise
                time.sleep(0.05)


def test_cross_lingual_language_filter_and_translation(retriever):
    # A French question restricted to French articles still gets the authentic Arabic twin.
    top = retriever.search("contrat de travail convention", langs=["fr"], mode="bm25", top_k=1,
                           with_translation=True)[0]
    assert top.article_id == "code_travail:6"
    assert [h.lang for h in top.evidence] == ["ar", "fr"]                 # Arabic first
    assert top.version("ar").retrieved is False and top.version("fr").retrieved is True
    # Without the translation step only French is returned.
    plain = retriever.search("contrat de travail convention", langs=["fr"], mode="bm25", top_k=1)[0]
    assert {h.lang for h in plain.evidence} == {"fr"}
    # An Arabic question finds the French-only article through the AR/FR merge of the hybrid run.
    ids = [r.article_id for r in retriever.search("عقد الشغل", top_k=3)]
    assert "code_travail:6" in ids


def test_code_and_version_filters(retriever):
    assert retriever.search("contrat", ["other_code"], mode="bm25") == []
    assert retriever.search("contrat", version="1999-01-01", mode="bm25") == []
    assert retriever.search("contrat", ["code_travail"], version="2024-01-01", mode="bm25")
    assert retriever.search("contrat", version="1999-01-01", mode="vector") == []
    with pytest.raises(ValueError):
        retriever.search("contrat", langs=["en"])


# --- answer ------------------------------------------------------------------------------------

def test_extract_citations_formats():
    ans = ("Oui [code_travail, art. 6]. Aussi [code_travail, Article 14 bis] et "
           "[code_statut_personnel, الفصل 18] [code_travail, art 6]")
    assert rag.extract_citations(ans) == ["code_travail:6", "code_travail:14 bis",
                                          "code_statut_personnel:18"]


def test_uncited_sentences():
    ans = "Le contrat est une convention entre deux parties [code_travail, art. 6]. Il faut un écrit pour tout."
    assert rag.uncited_sentences(ans) == ["Il faut un écrit pour tout."]


def test_answer_in_question_language_with_sources_and_disclaimer(retriever, monkeypatch):
    prompts = []

    def fake_llm(prompt, json_mode=False):
        prompts.append(prompt)
        return "Le contrat de travail est un accord entre vous et l'employeur [code_travail, art. 6]."

    monkeypatch.setattr(rag.llm_client, "generate", fake_llm)
    res = rag.answer_question("Qu'est-ce que le contrat de travail ? convention", retriever)
    assert res["language"] == "fr" and res["found"]
    assert res["citations"] == ["code_travail:6"] and res["unsupported_citations"] == []
    assert "simple French" in prompts[0] and "[code_travail, art. 6]" in prompts[0]
    text = res["text"]
    assert text.index(rag.AR_LABEL) < text.index(rag.FR_LABEL)       # Arabic shown first
    assert "عقد الشغل اتفاقية" in text and "Le contrat de travail est une convention" in text
    assert text.rstrip().endswith(rag.DISCLAIMER["fr"])


def test_not_found_is_localized_and_ends_with_disclaimer(retriever, monkeypatch):
    monkeypatch.setattr(rag.llm_client, "generate", lambda p, json_mode=False: "NOT_FOUND")
    res = rag.answer_question("nejem nekhdem bla contrat?", retriever)
    assert res["language"] == "derja_latn" and not res["found"]
    assert res["answer"] == rag.NOT_FOUND["derja_latn"] and res["sources"] == ""
    assert res["text"].endswith(rag.DISCLAIMER["derja_latn"])

    res = rag.answer_question("contrat", retriever, law_ids=["other_code"], answer_lang="en")
    assert res["answer"] == "Not found in these texts."
    assert res["text"].endswith("Information only, not legal advice. Check the official JORT text "
                                "or consult a lawyer.")
