import React, { useState } from "react";
import { api } from "../api.js";

export default function ReadView({ laws }) {
  const [law, setLaw] = useState(""); const [num, setNum] = useState("");
  const [a, setA] = useState(null); const [error, setError] = useState("");
  const go = async (e) => {
    e.preventDefault(); if (!law || !num.trim()) return; setError("");
    try { setA(await api.article(law, num.trim())); } catch (err) { setError(err.message); setA(null); }
  };
  return (
    <section>
      <div className="hero"><h1>Lire un article</h1><p className="lead">Choisissez un texte et un numéro d'article (ex. 18, 14 bis).</p></div>
      <form className="ask-box" onSubmit={go}>
        <select className="input law-select wide" value={law} onChange={(e) => setLaw(e.target.value)}>
          <option value="">Choisir un texte…</option>
          {laws.map((l) => <option key={l.law_id} value={l.law_id}>{l.title_fr}{l.in_force === false ? " (plus en vigueur)" : ""}</option>)}
        </select>
        <input className="input small-num" value={num} onChange={(e) => setNum(e.target.value)} placeholder="N°" />
        <button className="btn" disabled={!law || !num.trim()}>Lire</button>
      </form>
      {error && <div className="banner error">{error}</div>}
      {a && (
        <article className="card">
          <header className="card-head"><span className="art-link static">Article {a.article}</span>
            <span className={`law-tag ${a.in_force === false ? "old" : ""}`}>{a.title_fr}</span></header>
          <div className="bilingual">
            <div className="side ar" dir="rtl"><div className="side-label">النص الأصلي · authentique</div>
              {a.ar?.heading && <div className="heading">{a.ar.heading}</div>}<p>{a.ar?.text || "— لا يوجد —"}</p></div>
            <div className="side fr"><div className="side-label">Traduction informative</div>
              {a.fr?.heading && <div className="heading">{a.fr.heading}</div>}<p>{a.fr?.text || "— pas de version française —"}</p></div>
          </div>
        </article>
      )}
    </section>
  );
}
