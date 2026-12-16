import React, { useState } from "react";
import { api, LANG_LABEL } from "../api.js";
import ArticleCard from "../components/ArticleCard.jsx";

export default function SearchView({ laws, onOpen }) {
  const [q, setQ] = useState(""); const [law, setLaw] = useState(""); const [k, setK] = useState(5);
  const [res, setRes] = useState(null); const [error, setError] = useState(""); const [loading, setLoading] = useState(false);
  const run = async (e) => {
    e.preventDefault(); if (!q.trim()) return;
    setLoading(true); setError("");
    try { setRes(await api.search(q, law, Number(k))); } catch (err) { setError(err.message); setRes(null); }
    finally { setLoading(false); }
  };
  return (
    <section>
      <div className="hero"><h1>Rechercher dans les textes</h1>
        <p className="lead">Recherche hybride (mots-clés + sens) dans les versions arabe et française, sans génération de réponse.</p></div>
      <form className="ask-box" onSubmit={run}>
        <input className="input big" dir="auto" value={q} onChange={(e) => setQ(e.target.value)} placeholder="ex. congé de maternité · حضانة الأطفال · 5edma bla contrat" />
        <select className="input law-select" value={law} onChange={(e) => setLaw(e.target.value)}>
          <option value="">Tous les textes</option>
          {laws.map((l) => <option key={l.law_id} value={l.law_id}>{l.title_fr}</option>)}
        </select>
        <select className="input small" value={k} onChange={(e) => setK(e.target.value)}>{[5, 10, 15].map((n) => <option key={n}>{n}</option>)}</select>
        <button className="btn" disabled={loading || !q.trim()}>{loading ? "…" : "Rechercher"}</button>
      </form>
      {error && <div className="banner error">{error}</div>}
      {res && (
        <>
          <div className="meta"><span className="pill">{LANG_LABEL[res.language] || res.language}</span>
            {res.transliteration && <span className="pill soft">lu comme : <span dir="rtl">{res.transliteration}</span></span>}</div>
          <div className="cards">{res.results.map((a, i) => <ArticleCard key={a.article_id} a={a} rank={i + 1} onOpen={onOpen} />)}</div>
          {!res.results.length && <p className="muted">Aucun article trouvé.</p>}
        </>
      )}
    </section>
  );
}
