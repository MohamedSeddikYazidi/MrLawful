import React, { useState } from "react";
import { api } from "../api.js";
import ArticleCard from "../components/ArticleCard.jsx";

const TOPICS = ["droit de grève", "حرية التعبير", "el 7a9 fel ma", "conditions pour être président", "مكانة الإسلام", "durée du mandat présidentiel"];

export default function CompareView({ onOpen }) {
  const [t, setT] = useState(""); const [res, setRes] = useState(null);
  const [error, setError] = useState(""); const [loading, setLoading] = useState(false);
  const run = async (topic) => {
    const x = (topic ?? t).trim(); if (!x) return;
    setT(x); setLoading(true); setError("");
    try { setRes(await api.compare(x, 2)); } catch (e) { setError(e.message); } finally { setLoading(false); }
  };
  return (
    <section>
      <div className="hero"><h1>Constitution 2014 ↔ 2022</h1>
        <p className="lead">Comparez ce que disent les deux constitutions sur un même sujet. La constitution de 2014 n'est plus en vigueur.</p></div>
      <form className="ask-box" onSubmit={(e) => { e.preventDefault(); run(); }}>
        <input className="input big" dir="auto" value={t} onChange={(e) => setT(e.target.value)} placeholder="ex. droit de grève · حرية التعبير" />
        <button className="btn" disabled={loading || !t.trim()}>{loading ? "…" : "Comparer"}</button>
      </form>
      <div className="examples">{TOPICS.map((x) => <button key={x} className="ex" dir="auto" onClick={() => run(x)}>{x}</button>)}</div>
      {error && <div className="banner error">{error}</div>}
      {res && (
        <div className="compare">
          <div className="col"><h3 className="col-title old">2014 <span>· plus en vigueur</span></h3>
            {res.constitution_2014.map((a) => <ArticleCard key={a.article_id} a={a} onOpen={onOpen} compact />)}</div>
          <div className="col"><h3 className="col-title">2022 <span>· en vigueur</span></h3>
            {res.constitution_2022.map((a) => <ArticleCard key={a.article_id} a={a} onOpen={onOpen} compact />)}</div>
        </div>
      )}
    </section>
  );
}
