"""RAG answer for citizens, in the language of the question, with [code, art. N] citations.

Pipeline: detect the question language → hybrid retrieval over AR + FR articles (cross-lingual,
versions merged by aligned_id) → LLM answer in simple words, citing every claim → output:

    <answer in the question's language, each claim followed by [code, art. N]>

    Sources
    [code_travail, art. 14] مجلة الشغل / Code du travail
      النص الأصلي (Arabic, authentic text): ...
      Traduction informative (FR): ...

    <disclaimer>

The LLM never writes the "not found" message or the disclaimer itself: it answers the exact token
NOT_FOUND when the articles do not answer, and the fixed, localized texts below are added in
code, so they are always present and always worded the same way.
"""
from __future__ import annotations

import re

from src import config
from src.rag import llm_client
from src.rag.language import detect_language
from src.retrieval.hybrid import ArticleResult, HybridRetriever

NOT_FOUND_TOKEN = "NOT_FOUND"

NOT_FOUND = {
    "en": "Not found in these texts.",
    "fr": "Je n'ai pas trouvé la réponse dans ces textes.",
    "ar": "لم أجد الجواب في هذه النصوص.",
    "derja_ar": "ما لقيتش الجواب في النصوص هاذي.",
    "derja_latn": "Ma l9itech el jweb fel nousous hedhi.",
}
DISCLAIMER = {
    "en": "Information only, not legal advice. Check the official JORT text or consult a lawyer.",
    "fr": "Information uniquement, pas un avis juridique. Vérifiez le texte officiel au JORT "
          "ou consultez un avocat.",
    "ar": "للإعلام فقط، وليس استشارة قانونية. راجع النص الرسمي في الرائد الرسمي (JORT) أو استشر محاميًا.",
    "derja_ar": "معلومة برك، موش استشارة قانونية. ثبّت في النص الرسمي في الرائد الرسمي (JORT) ولا اسأل محامي.",
    "derja_latn": "Ma3louma bark, mouch istichara 9anouniya. Thabbet fel texte officiel fel JORT "
                  "walla es2el avocat.",
}
LANGUAGE_INSTRUCTION = {
    "en": "simple English",
    "fr": "simple French (français courant, pas de jargon juridique)",
    "ar": "simple Modern Standard Arabic (فصحى مبسطة)",
    "derja_ar": "Tunisian Derja written in Arabic script (الدارجة التونسية بالحروف العربية), "
                "the way people talk in Tunis",
    "derja_latn": "Tunisian Derja written in Latin script / Arabizi, like the question "
                  "(e.g. \"3andek el 7a9 fi ...\", \"lezmou ya3tik ...\")",
}
SOURCES_TITLE = {"en": "Sources", "fr": "Sources", "ar": "المصادر", "derja_ar": "المصادر",
                 "derja_latn": "Sources"}
AR_LABEL = "النص الأصلي بالعربية (النص الرسمي)"
FR_LABEL = "Traduction informative (FR)"
NO_AR = "(النص العربي غير موجود في الفهرس / version arabe absente de l'index)"

PROMPT = """You help ordinary Tunisian citizens understand the law. Answer the QUESTION using ONLY the
law articles below.

Rules:
1. Write the whole answer in {language}. Use short sentences and everyday words, no legal jargon;
   if a legal term is needed, explain it in a few simple words.
2. Every sentence that states something from the law must end with its source in exactly this
   form: [code, art. N], copied from the article headers below (e.g. [code_travail, art. 14]).
   Never cite an article that is not listed below. Do not invent numbers, delays or amounts.
3. The Arabic text is the authentic, legally binding version; the French text is only an
   informative translation. If they differ, follow the Arabic.
4. If the articles do not answer the question, reply with exactly {not_found} and nothing else.
5. If you use an article of constitution_2014, say that this constitution was replaced in 2022.
6. Explain what the text says; do not give personal legal advice. 3 to 6 sentences.
7. Do not add a disclaimer or a list of sources: they are added automatically.

QUESTION: {question}

ARTICLES:
{context}

ANSWER:"""

CITATION_RE = re.compile(
    r"\[\s*([a-z0-9_]+)\s*,\s*(?:art\.?|article|الفصل|فصل|ف\.)?\s*"
    r"([0-9]+(?:\s*(?:bis|ter|quater|quinquies|sexies|septies|octies|nonies|decies))?)\s*\]",
    re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.!?؟\n]+[.!?؟]?")


def cite(law_id: str, article: str) -> str:
    """Canonical citation string used in prompts and in the sources list."""
    return f"[{law_id}, art. {article}]"


def law_title(law_id: str) -> str:
    law = config.load_laws().get(law_id, {})
    titles = [t for t in (law.get("title_ar"), law.get("title_fr")) if t]
    return " / ".join(titles) or law_id


def _clip(text: str, max_chars: int) -> str:
    text = text.strip()
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + " …"


def format_context(results: list[ArticleResult], max_chars: int = 1500) -> str:
    """Render retrieved articles for the prompt: header, Arabic (authentic) first, then French."""
    blocks = []
    for r in results:
        lines = [f"{cite(r.law_id, r.article)} — {law_title(r.law_id)}"]
        ar, fr = r.version("ar"), r.version("fr")
        if ar:
            lines.append(f"Arabic (authentic text): {_clip(ar.text, max_chars)}")
        if fr:
            lines.append(f"French (traduction informative): {_clip(fr.text, max_chars)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _norm_article(num: str) -> str:
    return re.sub(r"\s+", " ", num.strip()).lower()


def extract_citations(answer: str) -> list[str]:
    """Return cited article ids ("code:N") in order of appearance, deduplicated."""
    out: list[str] = []
    for law, num in CITATION_RE.findall(answer):
        aid = f"{law.lower()}:{_norm_article(num)}"
        if aid not in out:
            out.append(aid)
    return out


def uncited_sentences(answer: str, min_chars: int = 25) -> list[str]:
    """Sentences long enough to state a fact but carrying no [code, art. N] citation.

    A citation placed at the start of the next sentence still counts for the previous one.
    """
    masked = CITATION_RE.sub("\x00", answer)  # "art." must not end a sentence
    pieces = [p.strip() for p in _SENTENCE_RE.findall(masked) if p.strip()]
    out = []
    for i, s in enumerate(pieces):
        nxt = pieces[i + 1] if i + 1 < len(pieces) else ""
        if len(s) >= min_chars and "\x00" not in s and not nxt.startswith("\x00"):
            out.append(s)
    return out


def format_sources(results: list[ArticleResult], cited: list[str], lang: str,
                   max_chars: int = 2000) -> str:
    """List the cited articles: authentic Arabic text first, then the French informative translation."""
    used: list[ArticleResult] = []
    for aid in cited:
        for r in results:
            if aid in r.article_ids and all(r is not u for u in used):
                used.append(r)
    blocks = [SOURCES_TITLE.get(lang, "Sources")]
    for r in used:
        lines = [f"{cite(r.law_id, r.article)} {law_title(r.law_id)}"]
        ar, fr = r.version("ar"), r.version("fr")
        lines.append(f"  {AR_LABEL}:\n    {_clip(ar.text, max_chars)}" if ar else f"  {NO_AR}")
        if fr:
            lines.append(f"  {FR_LABEL}:\n    {_clip(fr.text, max_chars)}")
        if config.load_laws().get(r.law_id, {}).get("in_force") is False:
            lines.append("  (constitution_2014: no longer in force / لم يعد ساري المفعول)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if used else ""


def render(answer: str, sources: str, disclaimer: str) -> str:
    """Full text shown to the citizen; the disclaimer is always the last line."""
    return "\n\n".join(p for p in (answer.strip(), sources, f"⚠️ {disclaimer}") if p)


def answer_question(question: str, retriever: HybridRetriever, law_ids: list[str] | None = None,
                    top_k: int = 5, langs: list[str] | None = None, version: str | None = None,
                    answer_lang: str | None = None) -> dict:
    """Detect language, retrieve (AR+FR), generate, and check citations.

    Returns {"language", "found", "answer", "sources", "disclaimer", "text", "citations",
    "unsupported_citations", "uncited_sentences", "results"}; "text" is the full rendering.
    """
    lang = answer_lang or detect_language(question)
    results = retriever.search(question, law_ids, top_k=top_k, langs=langs, version=version,
                               with_translation=True)
    body = ""
    if results:
        body = llm_client.generate(PROMPT.format(
            language=LANGUAGE_INSTRUCTION[lang], not_found=NOT_FOUND_TOKEN, question=question,
            context=format_context(results))).strip()
    found = bool(body) and NOT_FOUND_TOKEN not in body
    if not found:
        body = NOT_FOUND[lang]
    cited = extract_citations(body) if found else []
    retrieved = set().union(*(r.article_ids for r in results)) if results else set()
    sources = format_sources(results, cited, lang) if found else ""
    return {"language": lang, "found": found, "answer": body, "sources": sources,
            "disclaimer": DISCLAIMER[lang], "text": render(body, sources, DISCLAIMER[lang]),
            "citations": cited, "unsupported_citations": [c for c in cited if c not in retrieved],
            "uncited_sentences": uncited_sentences(body) if found else [], "results": results}
