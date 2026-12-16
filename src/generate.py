"""Prompts for the LLM steps: rewrite the query, answer with citations, check grounding.

Answers must cite every claim as [law_id, art. N]. When the articles do not answer, the LLM
returns the token NOT_FOUND and we print a fixed message (so it is always worded the same way).
"""
from __future__ import annotations

import re

from src import llm

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = ("Not found in the documents. / Introuvable dans les documents. / "
                     "لم يتم العثور على الجواب في الوثائق.")
INSUFFICIENT_MESSAGE = ("Insufficient evidence: the retrieved articles do not clearly support an "
                        "answer. / Preuves insuffisantes dans les documents.")
DISCLAIMER = ("Information only, not legal advice. Check the official text (JORT) or consult a "
              "lawyer. / Information uniquement, pas un avis juridique.")
CITATION_RE = re.compile(r"\[\s*([a-z0-9_]+)\s*,\s*art\.?\s*([0-9]+(?:\s*[a-z]+)?)\s*\]", re.I)

REWRITE_PROMPT = """You turn a citizen's question about Tunisian law into a search query.
The question may be in French, Arabic, Tunisian Derja (Arabic script) or Arabizi (Derja in Latin
letters with digits, e.g. "9anoun" = قانون, "5edma" = خدمة).
Write ONE line with the key legal terms in formal French AND in Modern Standard Arabic
(e.g. "congé annuel payé durée العطلة السنوية خالصة الأجر مدة"). No explanation.
{previous}
QUESTION: {question}
SEARCH QUERY:"""

ANSWER_PROMPT = """You explain Tunisian law to ordinary citizens. Answer the QUESTION using ONLY
the law articles below.
Rules:
1. Answer in the language of the question (Tunisian Derja if the question is in Derja), in 2 to 5
   short, simple sentences.
2. End every sentence that states something from the law with its source, copied from the article
   headers, exactly like [code_travail, art. 14]. Never cite an article not listed below.
   Never invent numbers, delays or amounts.
3. The Arabic text is authentic; the French text is an informative translation.
4. If the articles do not answer the question, reply with exactly {not_found} and nothing else.
{feedback}
QUESTION: {question}

ARTICLES:
{context}

ANSWER:"""

GROUNDING_PROMPT = """You check an answer against its sources.
Is EVERY claim in the ANSWER supported by the ARTICLES (same facts, numbers and conditions)?
Return JSON only: {{"grounded": true or false, "reason": "<one short sentence>"}}

ARTICLES:
{context}

ANSWER:
{answer}"""


def cite(chunk: dict) -> str:
    """Citation label of a chunk, e.g. [code_travail, art. 14]."""
    return f"[{chunk['law_id']}, art. {chunk['article_no']}]"


def format_context(chunks: list[dict], max_chars: int = 1500) -> str:
    """Render the chunks for a prompt: citation header, language, text (clipped)."""
    return "\n\n".join(f"{cite(c)} ({c['lang']})\n{c['text'][:max_chars]}" for c in chunks)


def citations(answer: str) -> list[str]:
    """Article ids cited in an answer, e.g. ['code_travail:14'], in order, without repeats."""
    found = [law.lower() + ":" + " ".join(no.split()) for law, no in CITATION_RE.findall(answer)]
    return list(dict.fromkeys(found))


def rewrite_query(question: str, previous: list[str]) -> str:
    """LLM query rewrite. On a retry, show the queries that failed so it tries other words."""
    hint = ""
    if previous:
        hint = "These queries found nothing relevant, use different words:\n" + "\n".join(previous)
    return llm.complete(REWRITE_PROMPT.format(question=question, previous=hint)).splitlines()[0]


def answer(question: str, chunks: list[dict], feedback: str = "") -> str:
    """Grounded answer with citations, or NOT_FOUND_TOKEN. `feedback` is set on the 2nd try."""
    extra = f"5. A previous answer was rejected: {feedback}. Stick strictly to the articles." if feedback else ""
    prompt = ANSWER_PROMPT.format(question=question, context=format_context(chunks),
                                  not_found=NOT_FOUND_TOKEN, feedback=extra)
    return llm.complete(prompt)


def answer_without_rag(question: str) -> str:
    """Baseline for evaluation: the same LLM with no documents."""
    return llm.complete("Answer this question about Tunisian law in 2 to 5 simple sentences, in the "
                        f"language of the question. Cite article numbers if you know them.\n\n{question}")


def check_grounding(chunks: list[dict], text: str) -> tuple[bool, str]:
    """(grounded?, reason). Citations to articles that were not retrieved fail without an LLM call."""
    allowed = {f"{c['law_id']}:{c['article_no']}" for c in chunks}
    unknown = [c for c in citations(text) if c not in allowed]
    if unknown:
        return False, f"cites articles that were not retrieved: {unknown}"
    if not citations(text):
        return False, "the answer cites no article"
    verdict = llm.complete_json(GROUNDING_PROMPT.format(context=format_context(chunks), answer=text))
    return bool(verdict.get("grounded", False)), str(verdict.get("reason", ""))
