import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function ArticleModal({ law_id, article, onClose }) {
  const [a, setA] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { api.article(law_id, article).then(setA).catch((e) => setError(e.message)); }, [law_id, article]);
  useEffect(() => {
    const k = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <h2>Article {article}</h2>
            <div className="muted">{a?.title_fr} · <span dir="rtl">{a?.title_ar}</span>{a?.in_force === false && " · plus en vigueur"}</div>
          </div>
          <button className="x" onClick={onClose} aria-label="Fermer">×</button>
        </div>
        {error && <div className="banner error">{error}</div>}
        {!a && !error && <p className="muted">Chargement…</p>}
        {a && (
          <div className="bilingual">
            <div className="side ar" dir="rtl">
              <div className="side-label">النص الأصلي · authentique</div>
              {a.ar?.heading && <div className="heading">{a.ar.heading}</div>}
              <p>{a.ar?.text || "— لا يوجد —"}</p>
            </div>
            <div className="side fr">
              <div className="side-label">Traduction informative</div>
              {a.fr?.heading && <div className="heading">{a.fr.heading}</div>}
              <p>{a.fr?.text || "— pas de version française —"}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
