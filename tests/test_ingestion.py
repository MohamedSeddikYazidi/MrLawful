"""Ingestion tests on small French and Arabic samples (no model download, no network).

Covers: Arabic normalization, PDF parsing + OCR detection, article splitting with hierarchy,
AR/FR alignment, per-language Chroma + BM25 indexing with replace semantics, retrieval.
"""
from __future__ import annotations

import hashlib

import pytest

from src.ingestion.aligner import align
from src.ingestion.arabic_normalize import normalize_arabic, normalize_for_search, tokenize
from src.ingestion.parser import clean_text, discover_sources, fix_reversed_arabic, parse_pdf
from src.ingestion.splitter import normalize_number, split_articles

FR_SAMPLE = """République Tunisienne
CODE DU TRAVAIL
LIVRE PREMIER
TITRE PREMIER
DISPOSITIONS GÉNÉRALES
CHAPITRE PREMIER - Du champ d'application
Article premier.- Le présent code s'applique aux établissements industriels.
Il s'applique également aux professions libérales.
Article 2 : Les dispositions du présent code ne s'appliquent pas aux cas visés à l'
Article 5 du code des obligations et des contrats.
CHAPITRE II
Du contrat de travail
Art. 6 - Le contrat de travail est une convention.
Article 6 bis (nouveau) - Le contrat à durée déterminée est conclu par écrit.
Article 6.- Texte répété par erreur.
TITRE II - DE LA DURÉE DU TRAVAIL
Article 7
La durée normale du travail est fixée à 48 heures par semaine.
"""

AR_SAMPLE = """الجمهورية التونسية
مجلة الشغل
الكتاب الأول
العنوان الأول
أحكام عامة
الباب الأول ـ في مجال التطبيق
الفصل الأوّل ـ تنطبق أحكام هذه المجلة على المؤسسات الصناعية.
وتنطبق أيضا على المهن الحرة.
الفصل 2 : لا تنطبق أحكام هذه المجلة على الحالات المنصوص عليها بـ
الفصل 5 من مجلة الالتزامات والعقود.
الباب الثاني
في عقد الشغل
الفصل ٦ ـ عقد الشغل اتفاقية يلتزم بمقتضاها أحد الطرفين.
الفصل 6 مكرر (جديد) ـ يبرم عقد الشغل لمدة معينة كتابيا.
الفصل 8
تضبط مدة العمل العادية بـ48 ساعة في الأسبوع.
"""


# --- normalization -----------------------------------------------------------------------------

def test_normalize_arabic_letters_diacritics_tatweel():
    assert normalize_arabic("أإآٱ") == "اااا"
    assert normalize_arabic("مستشفى") == "مستشفي"
    assert normalize_arabic("مجلة") == "مجله"
    assert normalize_arabic("الْعُطْلَةُ") == "العطله"          # diacritics
    assert normalize_arabic("الفصـــل") == "الفصل"            # tatweel
    assert normalize_arabic("الفصل ١٤") == "الفصل 14"         # Arabic-Indic digits
    assert normalize_arabic("ﻻ") == "لا"                      # presentation form (PDF extraction)


def test_normalize_for_search_keeps_french():
    assert normalize_for_search("Le Contrat à durée", "fr") == "Le Contrat à durée"
    assert normalize_for_search("إجازة", "ar") == "اجازه"
    assert "اجازه" in tokenize("الإجازة") or "اجازه" in tokenize("إجازة")


# --- parser ------------------------------------------------------------------------------------

def _make_pdf(path, pages: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def test_parse_pdf_detects_pages_without_text_layer(tmp_path):
    pdf = tmp_path / "code_x" / "fr.pdf"
    _make_pdf(pdf, ["Article premier - Le present code s'applique a tous.",
                    "",  # scanned page: no text layer
                    "Article 2 - Le droit au travail est garanti par la loi."])
    parsed = parse_pdf(pdf)
    assert (parsed.code, parsed.lang) == ("code_x", "fr")
    assert len(parsed.pages) == 3 and parsed.ocr_pages == [2]
    assert [a.article_no for a in split_articles(parsed.text, "code_x", "fr").articles] == ["1", "2"]


def test_discover_sources(tmp_path):
    for rel in ["code_a/fr.pdf", "code_a/ar.pdf", "code_b/ar.pdf", "code_b/notes.pdf"]:
        _make_pdf(tmp_path / rel, ["x"])
    found = discover_sources(tmp_path)
    assert set(found) == {"code_a", "code_b"}
    assert set(found["code_a"]) == {"ar", "fr"} and set(found["code_b"]) == {"ar"}


def test_clean_text_and_reversed_arabic():
    assert clean_text("Article 1 -  texte\n\n12\nPage 3 / 40\n") == "Article 1 - texte"
    assert fix_reversed_arabic("12 لصفلا\n13 لصفلا").splitlines()[0] == "الفصل 12"


# --- splitter ----------------------------------------------------------------------------------

def test_split_french_articles_and_hierarchy():
    res = split_articles(FR_SAMPLE, "code_travail", "fr")
    arts = {a.article_no: a for a in res.articles}
    assert [a.article_no for a in res.articles] == ["1", "2", "6", "6 bis", "7"]
    assert res.articles[0].article_id == "code_travail:1"
    assert res.articles[0].text.startswith("Le présent code")
    assert "professions libérales" in res.articles[0].text          # multi-line body
    assert "Article 5 du code des obligations" in arts["2"].text      # wrapped cross-reference
    assert arts["6 bis"].text.startswith("Le contrat à durée déterminée est conclu par écrit.")
    assert res.duplicates == ["6"]                                    # repeated heading kept as text
    assert "Article 6.- Texte répété" in arts["6 bis"].text
    assert arts["1"].chapter == ("LIVRE PREMIER > TITRE PREMIER - DISPOSITIONS GÉNÉRALES > "
                                 "CHAPITRE PREMIER - Du champ d'application")
    assert arts["6"].chapter.endswith("CHAPITRE II - Du contrat de travail")
    assert arts["7"].chapter == "LIVRE PREMIER > TITRE II - DE LA DURÉE DU TRAVAIL"  # chapter reset
    assert arts["7"].text.startswith("La durée normale")
    assert res.preamble_chars > 0


def test_split_arabic_articles_and_hierarchy():
    res = split_articles(AR_SAMPLE, "code_travail", "ar")
    arts = {a.article_no: a for a in res.articles}
    assert [a.article_no for a in res.articles] == ["1", "2", "6", "6 bis", "8"]
    # Original text kept for display (hamza alef, no normalization), heading removed.
    assert arts["1"].text.startswith("تنطبق أحكام هذه المجلة")
    assert "المهن الحرة" in arts["1"].text
    assert "الفصل 5 من مجلة الالتزامات" in arts["2"].text            # cross-reference not split
    assert arts["6 bis"].text == "يبرم عقد الشغل لمدة معينة كتابيا."
    assert arts["1"].chapter == "الكتاب الأول > العنوان الأول - أحكام عامة > الباب الأول ـ في مجال التطبيق"
    assert arts["6"].chapter.endswith("الباب الثاني - في عقد الشغل")
    assert arts["8"].text.startswith("تضبط مدة العمل")


@pytest.mark.parametrize("raw,expected", [
    ("الأول", "1"), ("الأوّل", "1"), ("premier", "1"), ("Premier", "1"), ("1er", "1"),
    ("14", "14"), ("014", "14"), ("١٤", "14"), ("14 bis", "14 bis"), ("14bis", "14 bis"),
    ("14  مكرر", "14 bis"), ("14 ثالثا", "14 ter"), ("14 Ter", "14 ter"),
])
def test_normalize_number(raw, expected):
    assert normalize_number(raw) == expected


def test_heading_variants():
    fr = "Article 1er : A.\nART. 3 - B.\nArt.4 - C.\nArticle 5 (modifié par la loi n° 96-62) - D.\n"
    assert [a.article_no for a in split_articles(fr, "x", "fr").articles] == ["1", "3", "4", "5"]
    ar = "الفصل 1 - أ.\nالفصل 3 (نقح بالقانون عدد 62 لسنة 1996) ـ ب.\nالفصل 4 مكرر: ج.\n"
    arts = split_articles(ar, "x", "ar").articles
    assert [a.article_no for a in arts] == ["1", "3", "4 bis"]
    assert arts[1].text == "ب."


# --- aligner -----------------------------------------------------------------------------------

def test_align_reports_missing_articles():
    fr = split_articles(FR_SAMPLE, "code_travail", "fr").articles
    ar = split_articles(AR_SAMPLE, "code_travail", "ar").articles
    rep = align("code_travail", ar, fr)
    assert rep.matched == ["1", "2", "6", "6 bis"]
    assert rep.missing_in_ar == ["7"] and rep.missing_in_fr == ["8"]
    assert rep.rate == pytest.approx(4 / 6)
    by_fr = {a.article_no: a for a in fr}
    by_ar = {a.article_no: a for a in ar}
    assert by_fr["6 bis"].aligned_id == "code_travail:6 bis:ar"
    assert by_ar["6 bis"].aligned_id == "code_travail:6 bis:fr"
    assert by_fr["7"].aligned_id == "" and by_ar["8"].aligned_id == ""


# --- indexer + retrieval -----------------------------------------------------------------------

class FakeEmbedder:
    """Deterministic hash-based embedder (no model download). Records what it embedded."""

    def __init__(self):
        self.seen: list[str] = []

    def embed_passages(self, texts):
        self.seen.extend(texts)
        return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

    def embed_query(self, text):
        return [b / 255 for b in hashlib.sha256(text.encode()).digest()[:8]]


@pytest.fixture
def index(tmp_path):
    from src.ingestion.indexer import LawIndex

    return LawIndex(chroma_dir=tmp_path / "chroma", bm25_dir=tmp_path / "bm25", embedder=FakeEmbedder())


def _aligned_samples():
    fr = split_articles(FR_SAMPLE, "code_travail", "fr").articles
    ar = split_articles(AR_SAMPLE, "code_travail", "ar").articles
    align("code_travail", ar, fr)
    return ar, fr


def test_index_metadata_and_normalized_embeddings(index):
    ar, fr = _aligned_samples()
    index.replace_code("code_travail", "ar", ar, version_date="2024-01-01", source_url="https://x/ar.pdf")
    index.replace_code("code_travail", "fr", fr)
    assert index.count("ar") == 5 and index.count("fr") == 5
    got = index.collections["ar"].get(ids=["code_travail:6 bis:ar"], include=["documents", "metadatas"])
    meta = got["metadatas"][0]
    assert meta == {"article_id": "code_travail:6 bis", "code": "code_travail", "article_no": "6 bis",
                    "language": "ar", "chapter": ar[3].chapter, "version_date": "2024-01-01",
                    "source_url": "https://x/ar.pdf", "aligned_id": "code_travail:6 bis:fr"}
    assert got["documents"][0] == "يبرم عقد الشغل لمدة معينة كتابيا."   # original text stored
    assert "تنطبق احكام هذه المجله" in index.embedder.seen[0]            # normalized text embedded


def test_reingesting_a_code_replaces_it(index):
    ar, fr = _aligned_samples()
    index.replace_code("code_travail", "fr", fr)
    index.replace_code("other_code", "fr", split_articles("Article 1 - X.\n", "other_code", "fr").articles)
    assert index.count("fr", "code_travail") == 5
    res = index.replace_code("code_travail", "fr", fr[:2])
    assert res == {"deleted": 5, "added": 2, "empty": 0}
    assert index.count("fr", "code_travail") == 2
    assert index.count("fr", "other_code") == 1                       # other codes untouched
    assert index.count("ar") == 0                                     # other language untouched


def test_bm25_per_language_and_hybrid_search(index):
    from src.retrieval.hybrid import HybridRetriever

    ar, fr = _aligned_samples()
    index.replace_code("code_travail", "ar", ar)
    index.replace_code("code_travail", "fr", fr)
    assert index.rebuild_bm25("ar") == 5 and index.rebuild_bm25("fr") == 5
    assert index.bm25_path("ar").is_file() and index.bm25_path("fr").is_file()

    r = HybridRetriever(index, bm25_dir=index.bm25_dir, expand=False)
    # Query without hamza / with ta marbuta variant still matches through normalization.
    top = r.search("مده العمل العاديه", mode="bm25", top_k=1)[0]
    assert top.article_id == "code_travail:8" and top.evidence[0].lang == "ar"
    top = r.search("durée normale du travail", mode="bm25", top_k=1)[0]
    assert top.article_id == "code_travail:7"
    hits = r.search("contrat de travail عقد الشغل", top_k=3)
    assert "code_travail:6" in [h.article_id for h in hits]
    assert {e.lang for h in hits for e in h.evidence} == {"ar", "fr"}  # both languages merged
    assert r.search("contrat", law_ids=["other_code"], mode="bm25") == []


def test_ingest_code_pipeline_with_missing_language(index, tmp_path):
    from src.ingestion.pipeline import ingest_code

    _make_pdf(tmp_path / "raw" / "code_y" / "fr.pdf",
              ["Article premier - Premier article du code.\nArticle 2 - Second article du code.", ""])
    rep = ingest_code("code_y", index, tmp_path / "raw", law_info={"version_date": {"fr": "2023-05-01"}},
                      processed_dir=tmp_path / "processed")
    assert rep["langs"]["ar"] == {"status": "missing_pdf"}
    fr = rep["langs"]["fr"]
    assert fr["articles"] == 2 and fr["ocr_pages"] == [2] and fr["added"] == 2
    assert rep["alignment"]["missing_in_ar"] == ["1", "2"] and rep["alignment"]["rate"] == 0
    assert (tmp_path / "processed" / "code_y.fr.json").is_file()
    meta = index.collections["fr"].get(ids=["code_y:1:fr"])["metadatas"][0]
    assert meta["version_date"] == "2023-05-01" and meta["source_url"] == ""


# --- formats seen in the real source PDFs (scripts/fetch_sources.py) ------------------------
@pytest.mark.parametrize("raw,expected", [
    ("الحادي عشر", "11"), ("الحادي والعشرون", "21"), ("المائة", "100"),
    ("المائة والثاني والأربعون", "142"), ("المائة وإحدى عشر", "111"), ("المائة وثالثة", "103"),
    ("الثالثون", "30"), ("األوّل", "1"),
])
def test_normalize_number_word_ordinals(raw, expected):
    assert normalize_number(raw) == expected


def test_real_world_arabic_headings():
    text = "\n".join([
        "الفصل1", "– أ.",                       # no space between word and number
        "الفصل الثّاني", "ب يحيل إلى أحكام الفصل3",  # cross-reference wrapped at end of line
        "من هذا القانون.",
        "الفصل", "–", "ج.",                     # number missing from the text layer -> inferred 3
        "الفصل", "الرابع", "– د.",              # ordinal on the next line
        "الفصل التاسع عش ر –", "هـ.",           # final letter split off by the PDF
    ])
    res = split_articles(text, "x", "ar")
    arts = {a.article_no: a.text for a in res.articles}
    assert list(arts) == ["1", "2", "3", "4", "19"]
    assert arts["1"] == "أ." and "من هذا القانون" in arts["2"]
    assert res.inferred == ["3"] and res.duplicates == []


def test_clean_text_keeps_article_number_line():
    assert clean_text("الفصل\n10\nنص.\n12") == "الفصل 10\nنص."


def test_fix_lam_alef_only_when_frequent():
    from src.ingestion.parser import fix_lam_alef

    glitchy = "األمن واإلدارة ال يجوز إال باألمر املعطيات واألفراد والأمر اإلسالم"
    fixed = fix_lam_alef(glitchy)
    assert "الأمن" in fixed and "والإدارة" in fixed and "لا يجوز" in fixed and "إلا" in fixed
    assert "المعطيات" in fixed
    assert fix_lam_alef("ال شيء هنا كامل") == "ال شيء هنا كامل"   # no glitch -> unchanged


def test_txt_source(tmp_path):
    (tmp_path / "loi_x").mkdir()
    (tmp_path / "loi_x" / "fr.txt").write_text("Article 1. - Texte.\n", encoding="utf-8")
    assert discover_sources(tmp_path) == {"loi_x": {"fr": tmp_path / "loi_x" / "fr.txt"}}
    parsed = parse_pdf(tmp_path / "loi_x" / "fr.txt")
    assert parsed.ocr_pages == [] and "Article 1" in parsed.text
