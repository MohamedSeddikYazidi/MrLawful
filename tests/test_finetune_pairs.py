"""scripts/build_finetune_pairs.py on a tiny fake corpus (offline: the LLM cache is pre-filled)."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_finetune_pairs as B  # noqa: E402

LAWS = {"code_travail": {"title_ar": "مجلة الشغل", "title_fr": "Code du travail"}}
AR = {"1": "يحق لكل عامل عطلة سنوية خالصة الأجر مدتها يوم عن كل شهر عمل",
      "2": "عقد الشغل هو اتفاقية يلتزم بمقتضاها العامل بتقديم خدماته للمؤجر مقابل أجر",
      "3": "لا يجوز تشغيل الأطفال دون سن السادسة عشرة في أي نشاط",
      "4": "يدفع الأجر نقدا في أجل لا يتجاوز شهرا وتسلم للعامل بطاقة خلاص",
      "5": "مدة العمل الأسبوعية لا تتجاوز ثمانية وأربعين ساعة في المؤسسات"}
FR = {"1": "Tout travailleur a droit à un congé annuel payé d'un jour par mois de travail",
      "2": "Le contrat de travail est une convention par laquelle le travailleur fournit ses services",
      "3": "Les enfants de moins de seize ans ne peuvent être employés dans aucune activité",
      "4": "Le salaire est payé en espèces dans un délai d'un mois avec une fiche de paie",
      "5": "La durée hebdomadaire du travail ne dépasse pas quarante-huit heures"}


def setup(tmp_path, monkeypatch):
    for lang, texts in (("ar", AR), ("fr", FR)):
        chap = "الباب الأول - عقد الشغل" if lang == "ar" else "CHAPITRE PREMIER - Du contrat de travail"
        arts = [{"article_id": f"code_travail:{n}", "article_no": n, "chapter": chap, "aligned_id": "",
                 "text": t} for n, t in texts.items()]
        (tmp_path / f"code_travail.{lang}.json").write_text(json.dumps(arts, ensure_ascii=False), encoding="utf-8")
    cache = tmp_path / "cache.jsonl"
    cache.write_text("\n".join(json.dumps({"article_id": f"code_travail:{n}", "questions": {
        "fr": "Combien de jours de congé j'ai par an ?", "derja_latn": "9adech men nhar conge 3andi fel 3am?",
        "derja_ar": "قداش من نهار كونجي عندي في العام؟", "ar": "كم يوم عطلة لي في السنة؟"}}, ensure_ascii=False)
        for n in AR), encoding="utf-8")
    monkeypatch.setattr(B, "CACHE_PATH", cache)
    heldout = {"code_travail:3"}
    return B.Corpus(LAWS, heldout, tmp_path, []), heldout


def build(c):
    rng = random.Random(0)
    return B.parallel_pairs(c, rng) + B.heading_pairs(c, rng) + B.citizen_pairs(c, rng, max_articles=0)


def test_sources_and_negatives(tmp_path, monkeypatch):
    c, heldout = setup(tmp_path, monkeypatch)
    rows = build(c)
    sources = {r["source"] for r in rows}
    assert {"parallel_ar_fr", "parallel_fr_ar", "heading", "citizen_fr", "citizen_derja_latn",
            "citizen_derja_ar", "citizen_ar"} <= sources
    for r in rows:
        assert set(r) >= {"query", "positive", "negative", "article_id", "source"}
        assert r["negative_id"] != r["article_id"] and r["negative_id"].startswith("code_travail:")
        assert r["negative"] != r["positive"]
    par = next(r for r in rows if r["source"] == "parallel_ar_fr")
    n = par["article_id"].split(":")[1]
    assert par["query"] == AR[n] and par["positive"] == FR[n] and par["negative"] in FR.values()
    fr_q = next(r for r in rows if r["source"] == "citizen_fr")
    assert fr_q["positive"] in FR.values()
    heads = {r["style"]: r for r in rows if r["source"] == "heading"}
    assert heads["fr"]["query"] == "Code du travail : Du contrat de travail" and heads["fr"]["positive"] in FR.values()
    assert heads["ar"]["query"] == "مجلة الشغل: عقد الشغل" and heads["ar"]["positive"] in AR.values()


def test_heldout_excluded_and_leakage_check(tmp_path, monkeypatch):
    c, heldout = setup(tmp_path, monkeypatch)
    rows = build(c)
    assert all(r["article_id"] not in heldout and r["negative_id"] not in heldout for r in rows)
    assert B.check_leakage(rows, heldout, set(), c.heldout_texts) == []
    leaked = rows + [{**rows[0], "positive": AR["3"]}]
    assert any("held-out article" in p for p in B.check_leakage(leaked, heldout, set(), c.heldout_texts))
    q = {B._norm_q(rows[0]["query"])}
    assert any("evaluation question" in p for p in B.check_leakage(rows, heldout, q, set()))


def test_ptcc_parsing(tmp_path):
    tsv = tmp_path / "p.tsv"
    tsv.write_text("ara\taeb\n"
                   "الفصل الأول: تونس دولة حرة.\tالفصل 1. تونس دولة حرّة يعني ما تدخّل فيها حتّى دولة\n"
                   "الفصل 2 يتمتع مجلس النواب\tالفصل 4. المجلس عندو استقلالية\n", encoding="utf-8")
    rows = B.load_ptcc(tsv)
    assert [r["article_no"] for r in rows] == ["1", "2"]   # row position breaks the OCR tie
    assert rows[0]["msa"] == "تونس دولة حرة." and rows[0]["derja"].startswith("تونس")


def test_heading_title():
    assert B.heading_title("CHAPITRE II - Du contrat de travail") == "Du contrat de travail"
    assert B.heading_title("الباب الأول: عقد الشغل") == "عقد الشغل"
    assert B.heading_title("TITRE III") == ""


def test_same_text_as_heldout_is_heldout(tmp_path, monkeypatch):
    c, heldout = setup(tmp_path, monkeypatch)
    # a second code repeating the held-out article's text word for word
    dup = [{"article_id": "code_bis:9", "article_no": "9", "chapter": "", "aligned_id": "", "text": FR["3"]}]
    (tmp_path / "code_bis.fr.json").write_text(json.dumps(dup, ensure_ascii=False), encoding="utf-8")
    c2 = B.Corpus({**LAWS, "code_bis": LAWS["code_travail"]}, heldout, tmp_path, [])
    assert c2.same_text_heldout == ["code_bis:9"] and "code_bis:9" in c2.heldout
    assert "code_bis:9" not in c2.texts["fr"]


def test_parse_json_answer_object_list_and_noise():
    obj = {"fr": "Combien de jours ?", "ar": "كم يوم؟"}
    assert B._parse_json_answer(json.dumps(obj)) == obj
    assert B._parse_json_answer(json.dumps([obj, {"fr": "x"}])) == obj          # list -> first
    assert B._parse_json_answer("Voici:\n" + json.dumps(obj) + "\nfin") == obj   # text around it
    assert B._parse_json_answer("") == {} and B._parse_json_answer("pas de json") == {}
