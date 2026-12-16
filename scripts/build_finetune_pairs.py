"""Build the fine-tuning set data/finetune/pairs.jsonl for multilingual-e5-small.

One JSON object per line:
  {"query", "positive", "negative", "article_id", "source", "negative_id", "style"}

Sources (the `source` field):
  parallel_ar_fr / parallel_fr_ar  Arabic article -> French article and back (cross-lingual)
  heading                          chapter/section title (with the code name) -> article, same language
  citizen_fr / citizen_ar /        LLM-generated citizen questions per article: simple French, simple
  citizen_derja_ar /               Arabic, Tunisian derja in Arabic script and in Latin "arabizi"
  citizen_derja_latn               (3/7/9...). Positive = FR article for French, AR article otherwise.
  ptcc                             PTCC (derja explanation -> MSA article of the 2014 constitution),
                                   data/external/ptcc/tunisian_constitution.tsv (columns ara, aeb),
                                   https://huggingface.co/datasets/AMR-KELEG/PTCC (MIT)

Hard negative: another article of the SAME code, ranked high by BM25 for the query (picked at random
among the top 3 so it is hard but less likely to be a second correct answer). BM25 runs over the
query's language (Arabic for ar/derja, French for fr); the negative is then taken in the positive's
language, so parallel pairs get a negative in the target language.

Held-out: every article listed in data/evaluation/questions.json (verified or not) is removed from the
whole pipeline (positives, negatives, BM25 candidates). A leakage check runs after building and
fails (exit code 1) if any held-out article id, article text or question text appears in the output.

python scripts/build_finetune_pairs.py                     # all sources (LLM calls are cached)
python scripts/build_finetune_pairs.py --no-llm            # skip citizen questions
python scripts/build_finetune_pairs.py --llm-articles 50   # limit LLM calls (testing)
python scripts/build_finetune_pairs.py --check-only        # re-run the leakage check on pairs.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.ingestion.arabic_normalize import ARABIC_CHAR_RE, normalize_arabic, tokenize  # noqa: E402
from src.ingestion.indexer import load_processed  # noqa: E402
from src.ingestion.splitter import normalize_number  # noqa: E402

FT_DIR = config.ROOT / "data" / "finetune"
PAIRS_PATH = FT_DIR / "pairs.jsonl"
CACHE_PATH = FT_DIR / "citizen_questions.jsonl"   # LLM answers, one per article (resumable)
PTCC_PATH = config.ROOT / "data" / "external" / "ptcc" / "tunisian_constitution.tsv"
PTCC_LAW = "constitution_2014"

CITIZEN_STYLES = ("fr", "ar", "derja_ar", "derja_latn")
NEG_TOP = 3            # pick the hard negative among the top-N BM25 hits
HEADING_MAX_ARTS = 3   # at most N articles per (heading, language): limits duplicate queries
MIN_CHARS = 80         # articles shorter than this get no generated questions
OUTAGE_WAITS = (30, 120, 300, 600)   # seconds to wait before each retry when the LLM call fails

PROMPT = """Here is one article of Tunisian law ({law}).

ARTICLE {num} (Arabic):
{ar}
{fr_block}
Write 4 questions that an ordinary Tunisian citizen with no legal training would ask, whose answer is
in this article. Use plain everyday words and a concrete personal situation, NOT legal jargon. Do not
quote the article, do not mention its number or the name of the law.
- "fr": simple everyday French.
- "ar": simple Arabic (easy Modern Standard Arabic, short sentence).
- "derja_ar": Tunisian derja in Arabic script, as people speak (e.g. نجم، شنوة، قداش، علاش، الباترون، نخدم).
- "derja_latn": the same kind of Tunisian derja written in Latin letters "arabizi" with digits
  3=ع 7=ح 9=ق 5=خ (e.g. "nejem", "chnowa", "9adech", "5edma", "3andi", "7a9").
The 4 questions may describe different situations. Return only JSON:
{{"fr": "...", "ar": "...", "derja_ar": "...", "derja_latn": "..."}}"""


# --------------------------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------------------------
def load_heldout(path: Path = config.QUESTIONS_PATH) -> tuple[set[str], set[str]]:
    """(article ids, normalized question texts) of the evaluation set; never used for training."""
    if not path.is_file():
        return set(), set()
    qs = json.loads(path.read_text(encoding="utf-8"))["questions"]
    ids = {a for q in qs for a in q.get("relevant_articles", [])}
    return ids, {_norm_q(q["question"]) for q in qs if q.get("question")}


def _norm_q(text: str) -> str:
    return " ".join(tokenize(text))


def strip_article_heading(text: str) -> str:
    """'الفصل 2: تونس ...' / 'الفصل الأول: ...' -> 'تونس ...' (PTCC rows start with the heading)."""
    return re.sub(r"^\W*الفصل\s*(?:\d+|ال\S+)\s*[.:\-–ـ]*\s*", "", text.replace("_", " ")).strip()


def ptcc_article_no(*texts: str, expected: str | None = None) -> str | None:
    """Article number from the 'الفصل N' headings: `expected` if one text agrees, else the first found."""
    found = []
    for t in texts:
        m = re.match(r"^\W*الفصل\s*(\d+|الاول)", normalize_arabic(t))
        if m and (no := normalize_number(m.group(1))).isdigit():
            found.append(no)
    if expected in found:
        return expected
    return found[0] if found else None


def load_ptcc(path: Path = PTCC_PATH) -> list[dict]:
    """[{article_id, article_no, msa, derja}] from the PTCC TSV (rows without a number are dropped).

    Both columns have OCR errors in the heading (row 52 reads "الفصل 2" in MSA, row 114 reads
    "الفصل 4" in derja). Rows are in article order, so the row position breaks the tie.
    """
    if not path.is_file():
        return []
    rows, seen = [], set()
    with path.open(encoding="utf-8", newline="") as f:
        for pos, r in enumerate(csv.DictReader(f, delimiter="\t"), 1):
            ara, aeb = (r.get("ara") or "").strip(), (r.get("aeb") or "").strip()
            no = ptcc_article_no(aeb, ara, expected=str(pos))
            if not no or no in seen or not ara or not aeb:
                continue
            seen.add(no)
            rows.append({"article_id": f"{PTCC_LAW}:{no}", "article_no": no,
                         "msa": strip_article_heading(ara), "derja": strip_article_heading(aeb)})
    return rows


class Corpus:
    """Articles by language and code, held-out articles removed; BM25 per (code, language)."""

    def __init__(self, laws: dict[str, dict], heldout: set[str], processed_dir: Path,
                 ptcc: list[dict]) -> None:
        self.laws = laws
        self.heldout = heldout
        # texts[lang][article_id] = {"code", "article_no", "chapter", "text"}
        self.texts: dict[str, dict[str, dict]] = {lang: {} for lang in config.LANGS}
        self.heldout_texts: set[str] = set()
        for code in laws:
            for lang in config.LANGS:
                for a in load_processed(code, lang, processed_dir):
                    if not a["text"].strip():
                        continue
                    if a["article_id"] in heldout:
                        self.heldout_texts.add(_norm_text(a["text"]))
                        continue
                    self.texts[lang][a["article_id"]] = {"code": code, "article_no": a["article_no"],
                                                         "chapter": a.get("chapter", ""), "text": a["text"]}
        # The 2014 constitution's Arabic side falls back to PTCC's (OCR'd) MSA text when not ingested.
        self.ptcc_fallback = not any(v["code"] == PTCC_LAW for v in self.texts["ar"].values())
        for r in ptcc:
            if r["article_id"] in heldout:
                self.heldout_texts.add(_norm_text(r["msa"]))
                self.heldout_texts.add(_norm_text(r["derja"]))
            elif self.ptcc_fallback:
                self.texts["ar"][r["article_id"]] = {"code": PTCC_LAW, "article_no": r["article_no"],
                                                     "chapter": "", "text": r["msa"]}
        # An article with the SAME text as a held-out one (e.g. constitution_2022:37 = 2014:31)
        # would leak its answer: hold it out too, in both languages.
        self.same_text_heldout = sorted({aid for lang in config.LANGS for aid, v in self.texts[lang].items()
                                         if _norm_text(v["text"]) in self.heldout_texts})
        for aid in self.same_text_heldout:
            self.heldout = self.heldout | {aid}
            for lang in config.LANGS:
                if aid in self.texts[lang]:
                    self.heldout_texts.add(_norm_text(self.texts[lang].pop(aid)["text"]))
        self._bm25: dict[tuple[str, str], tuple[list[str], object]] = {}

    def bm25(self, code: str, lang: str):
        key = (code, lang)
        if key not in self._bm25:
            from rank_bm25 import BM25Okapi

            ids = [i for i, v in self.texts[lang].items() if v["code"] == code]
            self._bm25[key] = (ids, BM25Okapi([tokenize(self.texts[lang][i]["text"]) for i in ids])
                               if ids else None)
        return self._bm25[key]

    def hard_negative(self, query: str, code: str, pos_id: str, rank_lang: str, target_lang: str,
                      rng: random.Random) -> tuple[str, str] | None:
        """(article_id, text in target_lang) of a high-BM25 article of `code` other than pos_id."""
        ids, bm = self.bm25(code, rank_lang)
        if bm is None:
            return None
        scores = bm.get_scores(tokenize(query))
        pos_text = _norm_text(self.texts[target_lang].get(pos_id, {}).get("text", ""))
        cands = []
        for i in sorted(range(len(ids)), key=lambda k: -scores[k]):
            aid = ids[i]
            t = self.texts[target_lang].get(aid)
            if aid == pos_id or aid in self.heldout or t is None or _norm_text(t["text"]) == pos_text:
                continue
            cands.append((aid, t["text"]))
            if len(cands) == NEG_TOP:
                break
        return rng.choice(cands) if cands else None


def _norm_text(text: str) -> str:
    return " ".join(normalize_arabic(text).split())


# --------------------------------------------------------------------------------------------
# pair sources
# --------------------------------------------------------------------------------------------
def _row(query, pos_id, positive, neg, source, style=""):
    return {"query": query.strip(), "positive": positive.strip(), "negative": neg[1].strip(),
            "article_id": pos_id, "source": source, "negative_id": neg[0], "style": style}


def parallel_pairs(c: Corpus, rng: random.Random) -> list[dict]:
    out = []
    for aid in sorted(set(c.texts["ar"]) & set(c.texts["fr"])):
        code = c.texts["ar"][aid]["code"]
        for src, tgt in (("ar", "fr"), ("fr", "ar")):
            q, p = c.texts[src][aid]["text"], c.texts[tgt][aid]["text"]
            neg = c.hard_negative(q, code, aid, src, tgt, rng)
            if neg:
                out.append(_row(q, aid, p, neg, f"parallel_{src}_{tgt}"))
    return out


def heading_title(label: str) -> str:
    """'CHAPITRE II - Du contrat de travail' -> 'Du contrat de travail'; '' when there is no title."""
    parts = re.split(r"\s*[-–—:.]\s+|\s+[-–—:]\s*", label, maxsplit=1)
    return parts[1].strip(" -–—:.") if len(parts) == 2 else ""


def heading_pairs(c: Corpus, rng: random.Random) -> list[dict]:
    out = []
    for lang in config.LANGS:
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for aid, a in c.texts[lang].items():
            titles = [t for t in (heading_title(h) for h in a["chapter"].split(" > ")) if t]
            if titles:   # most specific titled heading
                groups[(a["code"], titles[-1])].append(aid)
        for (code, title), aids in sorted(groups.items()):
            law = c.laws[code]["title_fr" if lang == "fr" else "title_ar"]
            query = f"{law} : {title}" if lang == "fr" else f"{law}: {title}"
            for aid in rng.sample(sorted(aids), min(HEADING_MAX_ARTS, len(aids))):
                neg = c.hard_negative(query, code, aid, lang, lang, rng)
                if neg:
                    out.append(_row(query, aid, c.texts[lang][aid]["text"], neg, "heading", lang))
    return out


def _valid_question(style: str, q) -> bool:
    if not isinstance(q, str) or not (8 <= len(q.strip()) <= 300):
        return False
    if re.search(r"(article|الفصل|fasl)\s*\d", q, re.I):
        return False
    arabic = bool(ARABIC_CHAR_RE.search(q))
    return arabic if style in ("ar", "derja_ar") else not arabic


def load_cache(path: Path | None = None) -> dict[str, dict]:
    path = path or CACHE_PATH
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["article_id"]] = r["questions"]
    return out


def ask_llm(article: dict, fr_text: str, law_title: str) -> dict:
    from src.rag import llm_client

    fr_block = f"\nSame article in French:\n{fr_text[:1500]}\n" if fr_text else ""
    raw = llm_client.generate(PROMPT.format(law=law_title, num=article["article_no"],
                                            ar=article["text"][:2500], fr_block=fr_block), json_mode=True)
    return {s: data[s].strip() for s in CITIZEN_STYLES
            if _valid_question(s, (data := _parse_json_answer(raw)).get(s))}


def _parse_json_answer(raw: str) -> dict:
    """The JSON object in the answer; a list of objects (some models return several) -> the first."""
    for candidate in (raw.strip(), *(m.group(0) for m in re.finditer(r"\{[^{}]*\}", raw, re.S))):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            data = next((d for d in data if isinstance(d, dict)), {})
        if isinstance(data, dict) and data:
            return data
    return {}


def citizen_pairs(c: Corpus, rng: random.Random, max_articles: int | None) -> list[dict]:
    cache = load_cache()
    todo = [aid for aid, a in sorted(c.texts["ar"].items()) if len(a["text"]) >= MIN_CHARS
            and aid not in cache]
    if max_articles is not None:
        todo = todo[:max(0, max_articles)]
    if todo:
        print(f"citizen questions: {len(cache)} cached, asking the LLM for {len(todo)} articles")
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            failures = 0
            for n, aid in enumerate(todo, 1):
                a = c.texts["ar"][aid]
                qs = None
                for wait in OUTAGE_WAITS:   # network outage / daily limit: wait, then retry the same article
                    try:
                        qs = ask_llm(a, c.texts["fr"].get(aid, {}).get("text", ""), c.laws[a["code"]]["title_ar"])
                        break
                    except Exception as e:  # noqa: BLE001
                        print(f"  {aid}: {e}; waiting {wait}s", flush=True)
                        time.sleep(wait)
                if qs is None:
                    failures += 1
                    if failures >= 3:   # ~30 min of failures on 3 articles in a row: stop, resume later
                        print(f"  stop at {aid}: LLM unavailable, run again later to resume", flush=True)
                        break
                    continue
                failures = 0
                if not qs:   # unusable answer: not cached, so the next run retries it
                    print(f"  [{n}/{len(todo)}] {aid:<28} (no valid question, will retry next run)")
                    continue
                cache[aid] = qs
                f.write(json.dumps({"article_id": aid, "questions": qs}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  [{n}/{len(todo)}] {aid:<28} {' | '.join(qs.values())[:110]}", flush=True)
    out = []
    for aid, qs in sorted(cache.items()):
        if aid in c.heldout or aid not in c.texts["ar"]:
            continue
        code = c.texts["ar"][aid]["code"]
        for style, q in qs.items():
            target = "fr" if style == "fr" and aid in c.texts["fr"] else "ar"
            neg = c.hard_negative(q, code, aid, "fr" if style == "fr" else "ar", target, rng)
            if neg:
                out.append(_row(q, aid, c.texts[target][aid]["text"], neg, f"citizen_{style}", style))
    return out


def ptcc_pairs(c: Corpus, ptcc: list[dict], rng: random.Random) -> list[dict]:
    out = []
    for r in ptcc:
        aid = r["article_id"]
        if aid in c.heldout or aid not in c.texts["ar"] or len(r["derja"]) < 20:
            continue
        neg = c.hard_negative(r["derja"], PTCC_LAW, aid, "ar", "ar", rng)
        if neg:
            out.append(_row(r["derja"], aid, c.texts["ar"][aid]["text"], neg, "ptcc", "derja_ar"))
    return out


# --------------------------------------------------------------------------------------------
# leakage check
# --------------------------------------------------------------------------------------------
def check_leakage(rows: list[dict], heldout_ids: set[str], heldout_questions: set[str],
                  heldout_texts: set[str]) -> list[str]:
    """Problems found (empty list = no leakage)."""
    problems = []
    for n, r in enumerate(rows, 1):
        for field in ("article_id", "negative_id"):
            if r.get(field) in heldout_ids:
                problems.append(f"line {n}: {field} {r[field]} is a held-out evaluation article")
        if _norm_q(r["query"]) in heldout_questions:
            problems.append(f"line {n}: query is an evaluation question: {r['query'][:80]}")
        for field in ("query", "positive", "negative"):
            if _norm_text(r[field]) in heldout_texts:
                problems.append(f"line {n}: {field} is the text of a held-out article")
    return problems


def read_pairs(path: Path = PAIRS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--no-llm", action="store_true", help="skip citizen questions")
    p.add_argument("--llm-articles", type=int, default=None, help="max NEW articles sent to the LLM")
    p.add_argument("--llm-model", default="openai/gpt-oss-120b",
                   help="Groq model for the citizen questions (20b writes poor arabizi; '' = .env GROQ_MODEL)")
    p.add_argument("--no-ptcc", action="store_true")
    p.add_argument("--check-only", action="store_true", help="only run the leakage check on pairs.jsonl")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    rng = random.Random(args.seed)
    if args.llm_model and config.LLM_PROVIDER == "groq":
        config.GROQ_MODEL = args.llm_model

    heldout_ids, heldout_qs = load_heldout()
    ptcc = [] if args.no_ptcc else load_ptcc()
    corpus = Corpus(config.load_laws(), heldout_ids, config.PROCESSED_DIR, ptcc)
    print(f"held-out: {len(heldout_ids)} articles, {len(heldout_qs)} questions"
          + (f"; + same text as a held-out article: {', '.join(corpus.same_text_heldout)}"
             if corpus.same_text_heldout else ""))
    heldout_ids = corpus.heldout
    print("training articles: " + ", ".join(f"{lang}={len(v)}" for lang, v in corpus.texts.items())
          + (" (constitution_2014 AR from PTCC)" if corpus.ptcc_fallback and ptcc else ""))

    if args.check_only:
        rows = read_pairs()
    else:
        rows = parallel_pairs(corpus, rng) + heading_pairs(corpus, rng)
        if not args.no_llm:
            rows += citizen_pairs(corpus, rng, args.llm_articles)
        rows += ptcc_pairs(corpus, ptcc, rng)
        rng.shuffle(rows)
        PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PAIRS_PATH.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} pairs -> {PAIRS_PATH}")
        for src, n in sorted(Counter(r["source"] for r in rows).items()):
            print(f"  {src:<22} {n}")

    problems = check_leakage(rows, heldout_ids, heldout_qs, corpus.heldout_texts)
    if problems:
        print(f"LEAKAGE CHECK FAILED ({len(problems)} problems):")
        for msg in problems[:20]:
            print("  " + msg)
        sys.exit(1)
    print(f"leakage check passed: {len(rows)} pairs, {len({r['article_id'] for r in rows})} articles, "
          f"none of the {len(heldout_ids)} held-out articles")


if __name__ == "__main__":
    main()
