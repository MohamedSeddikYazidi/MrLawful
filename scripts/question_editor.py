"""Streamlit helper to write evaluation questions by hand.

Pick an article, read its AR/FR text, type the citizen question, choose language and type, add
any other relevant articles, Save. Every save is validated (all article ids must exist in
data/processed) and appended to data/evaluation/questions.json with "verified": true.

streamlit run scripts/question_editor.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.evaluation import questions as Q  # noqa: E402

st.set_page_config(page_title="TN-LAW questions", layout="wide")


@st.cache_data
def catalog() -> dict[str, dict]:
    return Q.article_catalog()


def article_label(aid: str) -> str:
    a = cat[aid]
    snippet = (a["ar"] or a["fr"]).replace("\n", " ")[:70]
    return f"{aid}  {snippet}"


cat = catalog()
questions = Q.load()
laws = config.load_laws()

st.title("Evaluation questions")
st.caption(f"{config.QUESTIONS_PATH.relative_to(config.ROOT)} · {len(questions)} questions · "
           f"{len(cat)} articles ingested")
if not cat:
    st.warning("No ingested articles in data/processed: run `python scripts/ingest_all.py` first. "
               "Only not_in_corpus questions can be saved until then.")

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1. Article")
    ingested_laws = sorted({a["law"] for a in cat.values()})
    chosen = None
    if ingested_laws:
        law = st.selectbox("Law", ingested_laws,
                           format_func=lambda l: f"{l} · {laws.get(l, {}).get('title_fr', '')}")
        ids = [aid for aid, a in cat.items() if a["law"] == law]
        chosen = st.selectbox("Article", ids, format_func=article_label)
        used = [q["id"] for q in questions if chosen in q.get("relevant_articles", [])]
        if used:
            st.info(f"Already used by: {', '.join(used)}")
        a = cat[chosen]
        if a["chapter"]:
            st.caption(a["chapter"])
        if a["ar"]:
            st.markdown(f"<div dir='rtl' style='text-align:right;font-size:1.1em'>{a['ar']}</div>",
                        unsafe_allow_html=True)
        if a["fr"]:
            st.markdown("---")
            st.write(a["fr"])

with right:
    st.subheader("2. Question")
    qtype = st.selectbox("Type", list(Q.TYPES), help="\n".join(f"{k}: {v}" for k, v in Q.TYPES.items()))
    st.caption(Q.TYPES[qtype])
    with st.form("new_question", clear_on_submit=True):
        text = st.text_area("Citizen question", height=100,
                            placeholder="nejem nekhdem bla contrat? / الباترون نجم يطردني؟ / Puis-je ...")
        language = st.radio("Language", Q.LANGUAGES, horizontal=True)
        default = [] if qtype == "not_in_corpus" or not chosen else [chosen]
        relevant = st.multiselect("Relevant articles", list(cat), default=default, format_func=article_label,
                                  disabled=qtype == "not_in_corpus")
        qid = st.text_input("id", value=Q.next_id(questions))
        submitted = st.form_submit_button("Save", type="primary")

    if submitted:
        item = {"id": qid.strip(), "question": text.strip(), "language": language, "type": qtype,
                "relevant_articles": [] if qtype == "not_in_corpus" else relevant, "verified": True}
        errs = Q.validate_question(item, cat, {q["id"] for q in questions})
        if errs:
            for e in errs:
                st.error(e)
        else:
            Q.save(Q.load() + [item])  # re-read so edits made elsewhere are not lost
            st.session_state["saved"] = item["id"]
            st.rerun()
    if saved := st.session_state.pop("saved", None):
        st.success(f"Saved {saved}")

st.divider()
st.subheader("Question set")
problems = Q.validate_all(questions, cat)
c1, c2, c3 = st.columns(3)
c1.metric("Questions", len(questions))
c2.metric("Verified", sum(bool(q.get("verified")) for q in questions))
c3.metric("Invalid", len(problems))
if problems:
    with st.expander(f"{len(problems)} invalid questions"):
        for qid, errs in problems.items():
            st.write(f"**{qid}**: " + "; ".join(errs))
if questions:
    st.dataframe([{**q, "relevant_articles": ", ".join(q.get("relevant_articles", [])),
                   "ok": q.get("id") not in problems} for q in questions],
                 width="stretch", hide_index=True)
    with st.expander("Delete a question"):
        victim = st.selectbox("id", [q["id"] for q in questions])
        if st.button("Delete"):
            Q.save([q for q in Q.load() if q.get("id") != victim])
            st.rerun()
