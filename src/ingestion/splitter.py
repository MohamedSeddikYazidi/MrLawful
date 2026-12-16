"""Split a legal text into articles and keep the structural hierarchy as metadata.

French: "Article N" / "Art. N" ("Article premier", "Article 1er", "14 bis", "(nouveau)").
Arabic: "الفصل N" ("الفصل الأول", "14 مكرر", "(جديد)" / "(نقح ...)").
Hierarchy: LIVRE > TITRE > CHAPITRE > SECTION > Sous-section and
           الكتاب / الجزء > العنوان > الباب > القسم > الفرع.

The text is processed line by line. Headings are detected on a normalized copy of the line
(diacritics removed, Arabic digits → 0-9, a standalone tatweel "ـ" read as a dash), but the
article body keeps the original text for display.

A line is an article heading only if the number is followed by a separator (- – : .) or by
the end of the line, so wrapped cross-references such as "Article 5 du présent code" or
"الفصل 12 من هذه المجلة" at the start of a line are not split. A heading whose number was
already seen is kept as body text and counted in `duplicates`.

Article ids are language-agnostic ("code_travail:14", "code_travail:14 bis") so the Arabic
and French versions of an article share an id.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingestion.arabic_normalize import normalize_arabic

# --- article numbers -------------------------------------------------------------------------
AR_ORDINALS = {"الاول": 1, "الثاني": 2, "الثالث": 3, "الرابع": 4, "الخامس": 5, "السادس": 6,
               "السابع": 7, "الثامن": 8, "التاسع": 9, "العاشر": 10}   # normalized spelling
FR_ORDINALS = {"premier": 1, "1er": 1, "unique": 1}
SUFFIXES = ["bis", "ter", "quater", "quinquies", "sexies", "septies", "octies", "nonies", "decies"]
AR_SUFFIXES = {"مكرر": "bis", "ثالثا": "ter", "رابعا": "quater", "خامسا": "quinquies",
               "سادسا": "sexies", "سابعا": "septies", "ثامنا": "octies", "تاسعا": "nonies",
               "عاشرا": "decies"}

_SEP = r"\s*(?P<sep>[-–—.:]+|$)"
FR_ARTICLE_RE = re.compile(
    r"^(?:(?:Article|ARTICLE)\s+|(?:Art|ART)\.?\s*)(?P<num>(?i:premier|1er|unique)|\d+)"
    r"(?:\s*[-–]?\s*(?P<suf>(?i:" + "|".join(SUFFIXES) + r"))\b)?"
    r"(?:\s*\((?i:nouveau|nouvelle|modifi|ajout|abrog|compl)[^)]*\))?" + _SEP)
# Ordinals written in words (2022 constitution: "الفصل الحادي عشر", "الفصل المائة والثاني والأربعون").
_AR_UNITS = {**{k: v for k, v in AR_ORDINALS.items() if v < 10}, "الحادي": 1, "الواحد": 1}
_AR_TENS = {"عشر": 10, "عشره": 10, "العاشر": 10,
            **{w: 10 * n for n, ws in {2: ("العشرون", "العشرين"), 3: ("الثلاثون", "الثلاثين"),
                                       4: ("الاربعون", "الاربعين"), 5: ("الخمسون", "الخمسين"),
                                       6: ("الستون", "الستين"), 7: ("السبعون", "السبعين"),
                                       8: ("الثمانون", "الثمانين"), 9: ("التسعون", "التسعين")}.items()
               for w in ws}}
_AR_HUNDREDS = {"الماية": 100, "المايه": 100, "الميه": 100, "المية": 100}
# Cardinals used after the hundred ("المائة وواحد", "المائة وإحدى عشر"), normalized.
_AR_CARDINALS = {"واحد": 1, "احدى": 1, "احدي": 1, "اثنان": 2, "اثنين": 2, "اثني": 2, "ثلاثه": 3,
                 "اربعه": 4, "خمسه": 5, "سته": 6, "سبعه": 7, "ثمانيه": 8, "تسعه": 9}
_AR_ORD_WORDS = {**_AR_UNITS, **_AR_TENS, **_AR_HUNDREDS, **_AR_CARDINALS}
# lam-alef glitch inside words ("الثالثون" for "الثلاثون", "ثالثة" for "ثلاثة")
_AR_ORD_WORDS.update({(w[:2] + w[2:].replace("لا", "ال") if w.startswith("ال") else w.replace("لا", "ال")): v
                      for w, v in list(_AR_ORD_WORDS.items()) if "لا" in (w[2:] if w.startswith("ال") else w)})
_ORD_WORD_RE = "(?:" + "|".join(sorted(map(re.escape, _AR_ORD_WORDS), key=len, reverse=True)) + ")"
_AR_ORD_PHRASE = _ORD_WORD_RE + r"(?:\s+و?\s*" + _ORD_WORD_RE + r"){0,3}"


def _fix_swapped_lam(word: str) -> str:
    """'االول' (PDF lam-alef glitch for 'الأول', normalized) -> 'الاول'. Correct Arabic never has 'اال'."""
    return word.replace("اال", "الا")


def ar_ordinal_value(phrase: str) -> int | None:
    """'الحادي عشر' -> 11, 'المائة والثاني والاربعون' -> 142 (normalized input); None if not an ordinal."""
    total = 0
    for w in normalize_arabic(phrase).split():
        w = _fix_swapped_lam(w)
        if w not in _AR_ORD_WORDS and w.startswith("و"):
            w = _fix_swapped_lam(w[1:])
        if w not in _AR_ORD_WORDS:
            return None
        total += _AR_ORD_WORDS[w]
    return total or None


AR_ARTICLE_RE = re.compile(
    r"^الفصل\s*(?P<num>\d+|" + _AR_ORD_PHRASE + r")"
    r"(?:\s*[-–]?\s*(?P<suf>" + "|".join(AR_SUFFIXES) + r"))?"
    r"(?:\s*\(\s*(?:جديد|نقح|منقح|اضيف|مضاف|الغي|ملغي)[^)]*\))?" + _SEP)

# --- hierarchy -------------------------------------------------------------------------------
FR_LEVELS = {"livre": 0, "titre": 1, "chapitre": 2, "section": 3, "sous-section": 4}
AR_LEVELS = {"الكتاب": 0, "الجزء": 0, "العنوان": 1, "الباب": 2, "القسم": 3, "الفرع": 4}
_FR_ORD = (r"premi[eè]re?|unique|pr[ée]liminaire|[IVXLC]+|\d+"
           r"|(?:deux|trois|quatr|cinqu|six|sept|huit|neuv|dix|onz|douz)\w*i[eè]me")
FR_STRUCT_RE = re.compile(
    r"^(?P<kind>(?i:sous-section|livre|titre|chapitre|section))\s+(?P<ord>(?i:" + _FR_ORD + r"))\b"
    r"(?P<rest>\s*(?:[-–—.:].*|\s[A-ZÉÈÀÂÎÔÛÇ\"«].*)?)$")
_AR_ORD = "|".join(list(AR_ORDINALS) + ["الحادي", "التمهيدي", "تمهيدي", "الوحيد"]) + r"|\d+"
AR_STRUCT_RE = re.compile(
    r"^(?P<kind>" + "|".join(AR_LEVELS) + r")\s+(?P<ord>" + _AR_ORD + r")(?P<rest>(?:\s.*|[-–—.:].*)?)$")
MAX_TITLE_LINE = 150  # a heading's title on the next line is never longer than this


@dataclass
class Article:
    """One article of one code in one language. `text` is the original text (for display)."""

    code: str
    lang: str
    article_no: str              # canonical: "1", "14", "14 bis"
    text: str
    hierarchy: list[str] = field(default_factory=list)  # ["TITRE I - ...", "CHAPITRE II - ..."]
    aligned_id: str = ""         # chunk id of the same article in the other language

    @property
    def article_id(self) -> str:
        return f"{self.code}:{self.article_no}"

    @property
    def chunk_id(self) -> str:
        return f"{self.article_id}:{self.lang}"

    @property
    def chapter(self) -> str:
        return " > ".join(self.hierarchy)


@dataclass
class SplitResult:
    articles: list[Article]
    duplicates: list[str] = field(default_factory=list)  # repeated headings kept as body text
    preamble_chars: int = 0                              # text before the first article (dropped)
    inferred: list[str] = field(default_factory=list)    # numbers missing in the PDF, set to previous+1


def normalize_number(raw: str, suffix: str | None = None) -> str:
    """Map "الأول" / "premier" / "14" + "مكرر" / "14  bis" to "1", "14 bis", ..."""
    s = normalize_arabic(raw.strip())
    words = s.split()
    if suffix is None and len(words) > 1 and (words[-1] in AR_SUFFIXES or words[-1] in SUFFIXES):
        if ar_ordinal_value(" ".join(words[:-1])):   # "الحادي عشر مكرر"
            s, suffix = " ".join(words[:-1]), words[-1]
    if (val := ar_ordinal_value(s)) is not None:     # "الحادي عشر", "المائة والاول"
        s = str(val)
    if suffix is None:  # suffix may be glued to the number: "14 bis", "14 مكرر"
        m = re.fullmatch(r"(1er|\d+|[^\W\d]+)\s*[-–]?\s*(\S+)?", s)
        s, suffix = (m.group(1), m.group(2)) if m else (s, None)
    num = AR_ORDINALS.get(s) or FR_ORDINALS.get(s) or (int(s) if s.isdigit() else None)
    out = str(num) if num else s
    if suffix:
        suf = normalize_arabic(suffix)
        out += " " + AR_SUFFIXES.get(suf, suf)
    return out


def _detection_line(line: str, lang: str) -> str:
    """Normalized copy of a line used only to detect headings."""
    line = line.strip()
    if lang != "ar":
        return line
    line = re.sub(r"(?<!\S)ـ+(?!\S)", "-", line)  # "الفصل 14 ـ" : standalone tatweel = dash
    line = _fix_swapped_lam(normalize_arabic(line))  # "الفصل األوّل" (lam-alef glitch)
    line = re.sub(r"^(الفصل\s*الاول\s*)1(?!\d)", r"\1:", line)  # "الفصل الأوّل1 ..." (same length)
    # final letter split off by the PDF: "عش ر", "الستو ن" (only on heading-like lines)
    if line.startswith("الفصل"):
        line = re.sub(r"(?<=[؀-ۿ]) ([رن])(?=\s|[-–—.:]|$)", r"\1", line)
    return line


def _original_remainder(original: str, norm_line: str, norm_end: int, lang: str) -> str:
    """Text of the original line after the heading that matched norm_line[:norm_end]."""
    original = original.strip()
    if lang != "ar":
        return original[norm_end:].strip()
    if norm_end >= len(norm_line):
        return ""
    for i in range(len(original) + 1):
        if len(_detection_line(original[:i], lang)) >= norm_end:
            return original[i:].lstrip(" -–—.:ـ").rstrip()
    return ""


_SEP_ONLY_RE = re.compile(r"^\s*[-–—.:ـ]+\s*$")
# A heading-looking line that ends without separator and is followed by one of these is a
# wrapped cross-reference ("أحكام الفصل 28" / "من هذا القانون"), not an article heading.
_REF_CONTINUATION = {"ar": re.compile(r"^(?:من|و|او|أو|الى|إلى|الى|حتى|مكرر من)\s"),
                     "fr": re.compile(r"^(?:du|de la|des|de l'|à|et|ou|alinéa)\b", re.I)}


def _continues_reference(lines: list[str], idx: int, lang: str) -> bool:
    for nxt in lines[idx + 1: idx + 3]:
        if nxt.strip():
            return bool(_REF_CONTINUATION[lang].match(nxt.strip()))
    return False


def _fix_bare_ar_headings(lines: list[str], result: "SplitResult") -> None:
    """Repair headings where the PDF put the number elsewhere or lost it (in place).

    - "الفصل" / "المائة وأربعة": number on the next line -> joined.
    - "الفصل" / "–" with no number at all (digits missing from the PDF's text layer): numbered
      previous + 1, and recorded in result.inferred so the ingestion summary shows it.
    """
    last = 0
    for i, line in enumerate(lines):
        norm = _detection_line(line, "ar")
        if (m := AR_ARTICLE_RE.match(norm)) is not None:
            no = normalize_number(m.group("num"), m.group("suf")).split(" ")[0]
            last = int(no) if no.isdigit() else last
            continue
        if line.strip() != "الفصل" or i + 1 >= len(lines):
            continue
        nxt = lines[i + 1].strip()
        if re.match(r"\d", nxt) or ar_ordinal_value(re.sub(r"\d+$", "", nxt).strip(" -–—.:ـ")):
            lines[i], lines[i + 1] = "الفصل " + nxt, ""
            m = AR_ARTICLE_RE.match(_detection_line(lines[i], "ar"))
            no = normalize_number(m.group("num"), m.group("suf")).split(" ")[0] if m else ""
            last = int(no) if no.isdigit() else last
        elif _SEP_ONLY_RE.match(nxt) and last:
            last += 1
            lines[i] = f"الفصل {last}"
            result.inferred.append(str(last))


def split_articles(text: str, code: str, lang: str) -> SplitResult:
    """Split a code's text into articles; each article carries the hierarchy above it."""
    art_re = AR_ARTICLE_RE if lang == "ar" else FR_ARTICLE_RE
    struct_re = AR_STRUCT_RE if lang == "ar" else FR_STRUCT_RE
    levels = AR_LEVELS if lang == "ar" else FR_LEVELS

    result = SplitResult([])
    path: dict[int, str] = {}          # level -> heading label
    pending_title: int | None = None   # level whose title may be on the next line
    current: Article | None = None
    body: list[str] = []
    seen: set[str] = set()

    def close() -> None:
        if current is not None:
            current.text = "\n".join(body).strip().lstrip("-–—.:ـ ").strip()
            result.articles.append(current)

    lines = text.splitlines()
    if lang == "ar":
        _fix_bare_ar_headings(lines, result)
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        norm = _detection_line(line, lang)

        if (m := art_re.match(norm)) is not None and not m.group("sep") and _continues_reference(lines, idx, lang):
            m = None   # wrapped cross-reference: "... أحكام الفصل28" / "من هذا القانون."
            if current is not None:
                body.append(line.strip())
            continue

        if (m := struct_re.match(norm)) is not None:
            level = levels[m.group("kind").lower()]
            path = {lv: lab for lv, lab in path.items() if lv < level}
            path[level] = line.strip()
            title_part = m.group("rest").strip(" -–—.:")
            pending_title = level if not title_part else None
            continue

        if (m := art_re.match(norm)) is not None:
            number = normalize_number(m.group("num"), m.group("suf"))
            if number in seen:
                result.duplicates.append(number)
            else:
                close()
                seen.add(number)
                current = Article(code, lang, number, "", [path[k] for k in sorted(path)])
                body = []
                rest = _original_remainder(line, norm, m.end(), lang)
                if rest:
                    body.append(rest)
                pending_title = None
                continue

        if pending_title is not None:
            if len(line.strip()) <= MAX_TITLE_LINE:
                path[pending_title] += " - " + line.strip()
            pending_title = None
            continue

        if current is None:
            result.preamble_chars += len(line)
        else:
            body.append(line.strip())
    close()
    # An article with no body is usually a heading-only line ("Article 3 (abrogé)."): keep it,
    # retrieval simply won't rank it, and the aligner still sees the number.
    return result
