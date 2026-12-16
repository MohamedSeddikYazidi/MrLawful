"""Detect the language of a citizen's question so the answer can use the same language.

Labels:
- "fr"          French
- "ar"          Modern Standard Arabic (فصحى)
- "derja_ar"    Tunisian Derja in Arabic script   (شنوة حقي كي يطردني الباترون؟)
- "derja_latn"  Tunisian Derja in Latin script / Arabizi (nejem nekhdem bla contrat?)
- "en"          English (not a target audience, but answered in kind)

Rule-based on purpose: the questions are short, mixed (Derja + French words is the norm), and a
classifier trained on standard languages labels Derja as Arabic or French. The rules count
marker words; Arabizi digits (3, 5, 7, 9 inside a word) are a strong Derja signal.
"""
from __future__ import annotations

import re

from src.ingestion.arabic_normalize import TOKEN_RE, is_mostly_arabic, looks_like_arabizi, normalize_arabic

LANGUAGES = ("fr", "ar", "derja_ar", "derja_latn", "en")

# Normalized spelling (see normalize_arabic: ة→ه, أ/إ/آ→ا, ى→ي).
DERJA_AR_MARKERS = {
    "شنوه", "شنو", "شنيه", "شنيا", "شكون", "كيفاش", "علاش", "وقتاش", "وين", "وينو", "فاش", "قداش",
    "نجم", "ننجم", "تنجم", "ينجم", "تنجمش", "ننجمش", "ينجمش", "نجمش", "باش", "موش", "مش", "ماهوش",
    "ماهيش", "برشا", "برشه", "توه", "توا", "متاع", "متاعي", "متاعك", "متاعو", "متاعها", "متاعهم",
    "نحب", "تحب", "يحب", "نحبش", "زاده", "زادا", "ياخي", "باهي", "فما", "فماش", "معادش", "خاطر",
    "خاطرش", "هكا", "هاذي", "هاذا", "هذاكا", "الباترون", "باترون", "كونجي", "خدمه", "خدمتي", "نخدم",
    "يخدم", "تخدم", "مرتي", "راجلي", "بلاش", "اشنوه", "اشكون", "زعمه", "ياسر", "لازمني",
    "جات", "نعمل", "تعمل", "يعطيني", "عطاني", "خلصني", "يخلصني", "ولدي", "بنتي",
}
DERJA_LATN_MARKERS = {
    "nejem", "najem", "nnajem", "nejjem", "tnajem", "tnejem", "ynajem", "ynejem", "njem", "chnowa",
    "chnoua", "chnouwa", "chnia", "chniya", "chneya", "chkoun", "kifech", "kifach", "kifeh", "3lech",
    "alech", "3lach", "wa9tech", "wakteh", "9adech", "qadech", "kadech", "mte3", "mta3", "mte3i",
    "mta3i", "mte3ek", "mte3ou", "bech", "bach", "mouch", "moch", "mech", "barcha", "barsha", "tawa",
    "taw", "n7eb", "nheb", "t7eb", "theb", "ya3ni", "fama", "famma", "famech", "5ater", "khater",
    "ena", "enti", "inti", "howa", "hiya", "a3tini", "ya5ou", "ye5ou", "yekhou", "patron", "conge",
    "5edma", "khedma", "nekhdem", "n5adem", "nekhdim", "5addem", "chehriya", "mrati", "rajli", "bla",
    "wled", "weldi", "binti", "zeda", "zada", "lezem", "lezemni", "yetrodni", "tardouni", "tarduni",
    "sghar", "tla9", "tlaq", "3andi", "3andek", "andi", "ama", "wala", "walla", "kan", "ken", "el",
    "fel", "mel", "lel", "ya", "chkoun", "3lih", "3liya", "ma3andich", "manajemch", "manejemch",
}
# Words that look like Derja markers but are also very common French (kept out of the Derja count).
FR_MARKERS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "est", "et", "en", "que", "qui", "pour", "pas",
    "dans", "je", "mon", "ma", "mes", "il", "elle", "nous", "vous", "peut", "puis", "quel", "quelle",
    "quels", "quelles", "comment", "combien", "droit", "droits", "avoir", "être", "sont", "au", "aux",
    "avec", "sans", "sur", "ce", "cette", "mon", "ai", "suis", "employeur", "travail", "si", "ou",
    "quand", "pourquoi", "dois", "doit", "faut", "une", "y", "a", "t", "on", "me", "se",
}
EN_MARKERS = {
    "the", "is", "are", "can", "my", "what", "how", "do", "does", "i", "if", "employer", "rights",
    "right", "law", "allowed", "have", "to", "of", "and", "for", "when", "why", "who", "with",
    "without", "should", "must", "an", "a", "it",
}
_DERJA_NEGATION_RE = re.compile(r"^ما.{2,}ش$")          # ماخلصنيش, ماعطانيش
_ARABIZI_NEGATION_RE = re.compile(r"^ma[a-z0-9]{3,}(?:ch|sh)$")  # ma5alsounich, majech


def detect_language(text: str) -> str:
    """Return one of LANGUAGES for a question (see module docstring)."""
    tokens = TOKEN_RE.findall(normalize_arabic(text))
    if not tokens:
        return "fr"
    if is_mostly_arabic(text):
        ar_tokens = [t for t in tokens if re.search(r"[؀-ۿ]", t)]
        score = sum(1 for t in ar_tokens if t in DERJA_AR_MARKERS or _DERJA_NEGATION_RE.match(t))
        # Latin words inside an Arabic-script question (conge, patron, cnss) are typical of Derja too.
        latin = [t for t in tokens if t not in ar_tokens and t in DERJA_LATN_MARKERS]
        return "derja_ar" if score + len(latin) >= 1 else "ar"
    derja = sum(1 for t in tokens if t in DERJA_LATN_MARKERS or _ARABIZI_NEGATION_RE.match(t))
    arabizi = sum(1 for t in tokens if looks_like_arabizi(t))
    fr = sum(1 for t in tokens if t in FR_MARKERS)
    en = sum(1 for t in tokens if t in EN_MARKERS)
    if arabizi or derja >= 2 or (derja >= 1 and derja >= fr and derja >= en):
        return "derja_latn"
    if en > fr:
        return "en"
    return "fr"
