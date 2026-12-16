import React, { useState } from "react";
import { api, LANG_LABEL, isRtl } from "../api.js";
import ArticleCard from "../components/ArticleCard.jsx";

const EXAMPLES = [
  { tag: "Derja", q: "مرتي تنجم تطلب الطلاق؟" },
  { tag: "Arabizi", q: "nejem nekhdem bla contrat?" },
  { tag: "Arabizi", q: "9adech men nhar 3otla 3andi fel 3am?" },
  { tag: "Français", q: "Mon employeur peut-il me licencier sans préavis ?" },
  { tag: "عربي", q: "ما هي المدة القصوى للعمل في الأسبوع؟" },
  { tag: "Français", q: "Une entreprise peut-elle utiliser mes données sans mon accord ?" },
];
const CITE = /\[\s*([a-z0-9_]+)\s*,\s*(?:art\.?|article|الفصل|فصل)?\s*([0-9]+(?:\s*(?:bis|ter|quater))?)\s*\]/gi;

function Answer({ text, onOpen }) {
  const parts = []; let last = 0, m, k = 0;
  CITE.lastIndex = 0;
  while ((m = CITE.exec(text)) !== null) {
    if (m.index > last) parts.push(text.slice(last, m.index));
    const [, law, num] = m;
    parts.push(<button key={k++} className="cite" onClick={() => onOpen(law, num.trim())}>Art. {num.trim()}</button>);
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return <>{parts}</>;
}

export default function AskView({ laws, onOpen }) {
  const [q, setQ] = useState("");
  const [law, setLaw] = useState("");
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);

  const ask = async (text) => {
    const question = (text ?? q).trim();
    if (!question || loading) return;
    setLoading(true); setQ("");
    try { const r = await api.ask(question, law); setItems((x) => [{ question, r }, ...x]); }
    catch (e) { setItems((x) => [{ question, error: e.message }, ...x]); }
    finally { setLoading(false); }
  };

  return (
    <section>
      <div className="hero">
        <h1>Posez votre question <span dir="rtl">· اسأل على حقك</span></h1>
        <p className="lead">En français, en arabe, en derja ou en arabizi. La réponse cite les articles de loi.</p>
      </div>
      <form className="ask-box" onSubmit={(e) => { e.preventDefault(); ask(); }}>
        <input className="input big" dir="auto" value={q} onChange={(e) => setQ(e.target.value)} maxLength={1000}
               placeholder="ex. nejem nekhdem bla contrat ?  ·  الباترون ينجم يطردني؟" />
        <select className="input law-select" value={law} onChange={(e) => setLaw(e.target.value)}>
          <option value="">Tous les textes</option>
          {laws.map((l) => <option key={l.law_id} value={l.law_id}>{l.title_fr}</option>)}
        </select>
        <button className="btn" disabled={loading || !q.trim()}>{loading ? "Recherche…" : "Demander"}</button>
      </form>
      <div className="examples">
        {EXAMPLES.map((e) => (
          <button key={e.q} className="ex" dir="auto" onClick={() => ask(e.q)} disabled={loading}>
            <span className="ex-tag">{e.tag}</span>{e.q}
          </button>
        ))}
      </div>
      {loading && <div className="loading"><span className="dot" /> Recherche des articles et rédaction de la réponse…</div>}
      <div className="history">
        {items.map(({ question, r, error }, i) => (
          <article key={i} className="qa">
            <div className="q" dir="auto">{question}</div>
            {error ? <div className="banner error">{error}</div> : (
              <>
                <div className="meta">
                  <span className="pill">{LANG_LABEL[r.language] || r.language}</span>
                  {r.transliteration && <span className="pill soft" title="Arabizi converti en écriture arabe avant la recherche">lu comme : <span dir="rtl">{r.transliteration}</span></span>}
                  {!r.found && <span className="pill warn">Pas dans ces textes</span>}
                </div>
                <div className={`answer ${isRtl(r.language) ? "rtl" : ""}`} dir={isRtl(r.language) ? "rtl" : "ltr"}>
                  <Answer text={r.answer} onOpen={onOpen} />
                </div>
                <div className="disclaimer" dir="auto">⚠️ {r.disclaimer}</div>
                {r.sources.length > 0 && (
                  <details className="sources" open={i === 0}>
                    <summary>Articles cités ({r.sources.length}) · الفصول المعتمدة</summary>
                    <div className="cards">{r.sources.map((a) => <ArticleCard key={a.article_id} a={a} onOpen={onOpen} />)}</div>
                  </details>
                )}
              </>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}
