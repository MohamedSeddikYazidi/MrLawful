import React, { useState } from "react";

export function LawTag({ a }) {
  return (
    <span className={`law-tag ${a.in_force === false ? "old" : ""}`} title={a.title_fr}>
      {a.title_fr}{a.in_force === false && " · plus en vigueur"}
    </span>
  );
}

export default function ArticleCard({ a, onOpen, rank, compact }) {
  const [full, setFull] = useState(false);
  const clip = (t) => (!t ? t : full || t.length <= 420 ? t : t.slice(0, 420) + " …");
  return (
    <article className="card">
      <header className="card-head">
        {rank && <span className="rank">#{rank}</span>}
        <button className="art-link" onClick={() => onOpen && onOpen(a.law_id, a.article)}>Art. {a.article}</button>
        <LawTag a={a} />
      </header>
      {a.heading && !compact && <div className="heading">{a.heading}</div>}
      <div className={`bilingual ${compact ? "stack" : ""}`}>
        <div className="side ar" dir="rtl">
          <div className="side-label">النص الأصلي · authentique</div>
          <p>{clip(a.ar) || <span className="muted">— لا يوجد نص عربي لهذا الفصل —</span>}</p>
        </div>
        <div className="side fr">
          <div className="side-label">Traduction informative</div>
          <p>{clip(a.fr) || <span className="muted">— pas de version française —</span>}</p>
        </div>
      </div>
      {((a.ar && a.ar.length > 420) || (a.fr && a.fr.length > 420)) && (
        <button className="more" onClick={() => setFull(!full)}>{full ? "Réduire" : "Lire tout l'article"}</button>
      )}
    </article>
  );
}
