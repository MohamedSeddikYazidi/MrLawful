"""Evaluation question schema and validation (offline, uses a tiny fake data/processed)."""
import json

from src.evaluation import questions as Q


def make_catalog(tmp_path):
    for law, lang, nos in [("constitution_2014", "ar", ["21"]), ("constitution_2022", "ar", ["23"]),
                           ("code_travail", "ar", ["14", "14 bis"]), ("code_travail", "fr", ["14"])]:
        arts = [{"article_id": f"{law}:{n}", "article_no": n, "chapter": "", "aligned_id": "", "text": f"{lang} {n}"}
                for n in nos]
        (tmp_path / f"{law}.{lang}.json").write_text(json.dumps(arts), encoding="utf-8")
    return Q.article_catalog(tmp_path)


def q(**kw):
    base = {"id": "q001", "question": "nejem nekhdem bla contrat?", "language": "derja", "type": "simple",
            "relevant_articles": ["code_travail:14"], "verified": True}
    return {**base, **kw}


def test_catalog_merges_languages(tmp_path):
    cat = make_catalog(tmp_path)
    assert cat["code_travail:14"]["ar"] == "ar 14" and cat["code_travail:14"]["fr"] == "fr 14"
    assert "code_travail:14 bis" in cat and cat["code_travail:14 bis"]["fr"] == ""


def test_validate_rules(tmp_path):
    cat = make_catalog(tmp_path)
    assert Q.validate_question(q(), cat) == []
    assert any("no such article" in e for e in Q.validate_question(q(relevant_articles=["code_travail:999"]), cat))
    assert any("not ingested" in e for e in Q.validate_question(q(relevant_articles=["loi_2004_63:1"]), cat))
    assert any("language" in e for e in Q.validate_question(q(language="derja_ar"), cat))
    assert any("type" in e for e in Q.validate_question(q(type="easy"), cat))
    assert any("duplicate id" in e for e in Q.validate_question(q(), cat, {"q001"}))
    assert Q.validate_question(q(type="not_in_corpus", relevant_articles=[]), cat) == []
    assert Q.validate_question(q(type="not_in_corpus"), cat)
    assert Q.validate_question(q(relevant_articles=[]), cat)
    assert Q.validate_question(q(type="multi_article"), cat)
    assert Q.validate_question(q(type="multi_article", relevant_articles=["code_travail:14", "code_travail:14 bis"]), cat) == []
    assert Q.validate_question(q(type="version_change", relevant_articles=["constitution_2014:21"]), cat)
    assert Q.validate_question(q(type="version_change",
                                 relevant_articles=["constitution_2014:21", "constitution_2022:23"]), cat) == []


def test_save_load_roundtrip_and_ids(tmp_path):
    cat = make_catalog(tmp_path)
    path = tmp_path / "eval" / "questions.json"
    items = [q(), q(id="q007", question="مرتي تنجم تطلب الطلاق؟", language="derja", type="not_in_corpus",
                    relevant_articles=[])]
    Q.save(items, path)
    assert Q.load(path) == items
    assert Q.next_id(items) == "q008"
    assert Q.validate_all(items, cat) == {}
    assert set(Q.validate_all(items + [q()], cat)) == {"q001"}
