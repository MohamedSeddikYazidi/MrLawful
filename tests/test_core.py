"""Fast CPU tests: no model download, no API call."""
from src.eval_retrieval import hit_at_k, mrr, recall_at_k
from src.generate import citations
from src.ingest import chunk_article
from src.retrieval import rrf_fuse, unique_articles
from src.text import normalize, tokenize

ARTICLE = {"article_id": "code_travail:14", "law_id": "code_travail", "article_no": "14",
           "lang": "fr", "chapter": "", "source_url": ""}


def test_short_article_is_one_chunk_with_metadata():
    chunks = chunk_article({**ARTICLE, "text": "Le contrat de travail est conclu librement."}, 200, 40)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "code_travail:14:fr:0"
    assert chunks[0]["law_id"] == "code_travail" and chunks[0]["article_no"] == "14"


def test_long_article_chunks_overlap():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_article({**ARTICLE, "text": " ".join(words)}, chunk_words=100, overlap_words=20)
    parts = [c["text"].split() for c in chunks]
    assert parts[0][-20:] == parts[1][:20]          # 20 shared words
    assert parts[-1][-1] == "w249"                   # nothing lost at the end
    assert all(len(p) <= 100 for p in parts)


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    order = [i for i, _ in fused]
    assert order[0] == 1                             # ranks 1 and 2
    assert order[1] == 3                             # ranks 3 and 1
    assert set(order) == {1, 2, 3, 4}
    assert abs(dict(fused)[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_unique_articles_merges_languages():
    chunks = [{"article_id": "a:1", "lang": "ar"}, {"article_id": "a:1", "lang": "fr"},
              {"article_id": "a:2", "lang": "fr"}]
    assert [c["article_id"] for c in unique_articles(chunks)] == ["a:1", "a:2"]


def test_arabic_normalization_unifies_spellings():
    assert normalize("أحكام") == normalize("احكام")
    assert normalize("مُدَّة") == normalize("مدة")
    assert tokenize("Congé ١٤ jours") == ["congé", "14", "jours"]


def test_metrics():
    ranked = ["x", "g1", "y", "g2"]
    assert hit_at_k(ranked, ["g1"], 1) == 0 and hit_at_k(ranked, ["g1"], 2) == 1
    assert recall_at_k(ranked, ["g1", "g2"], 3) == 0.5
    assert mrr(ranked, ["g2", "g1"]) == 0.5


def test_citations_are_parsed_and_deduplicated():
    text = "Oui [code_travail, art. 14]. Et aussi [constitution_2022, art 5] [code_travail, art. 14]."
    assert citations(text) == ["code_travail:14", "constitution_2022:5"]
