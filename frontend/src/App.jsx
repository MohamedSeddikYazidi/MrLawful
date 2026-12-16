import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import AskView from "./views/AskView.jsx";
import SearchView from "./views/SearchView.jsx";
import CompareView from "./views/CompareView.jsx";
import ReadView from "./views/ReadView.jsx";
import ArticleModal from "./components/ArticleModal.jsx";

const TABS = [
  { id: "ask", label: "Poser une question", ar: "اسأل" },
  { id: "search", label: "Rechercher", ar: "ابحث" },
  { id: "compare", label: "Constitution 2014 ↔ 2022", ar: "قارن" },
  { id: "read", label: "Lire un article", ar: "اقرأ" },
];

export default function App() {
  const [tab, setTab] = useState("ask");
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(null); // {law_id, article}

  useEffect(() => { api.health().then(setHealth).catch((e) => setError(e.message)); }, []);
  const laws = health?.laws || [];
  const total = health ? Object.values(health.articles).reduce((a, b) => a + b, 0) : null;
  const openArticle = (law_id, article) => setOpen({ law_id, article });

  return (
    <div className="page">
      <header className="top">
        <div className="brand">
          <div className="seal">§</div>
          <div>
            <div className="brand-name">9anouni <span className="brand-ar">قانوني</span></div>
            <div className="brand-sub">Vos droits dans la loi tunisienne · حقوقك في القانون التونسي</div>
          </div>
        </div>
        <div className="stat">{error ? <span className="err-dot">Serveur hors ligne</span>
          : <><b>{total ?? "…"}</b> articles · <b>{laws.length || "…"}</b> textes</>}</div>
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button key={t.id} className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
            {t.label} <span className="tab-ar">{t.ar}</span>
          </button>
        ))}
      </nav>

      <main className="main">
        {error && <div className="banner error">Impossible de joindre le serveur ({error}). Lancez <code>run_app.bat</code>.</div>}
        {tab === "ask" && <AskView laws={laws} onOpen={openArticle} />}
        {tab === "search" && <SearchView laws={laws} onOpen={openArticle} />}
        {tab === "compare" && <CompareView onOpen={openArticle} />}
        {tab === "read" && <ReadView laws={laws} />}
      </main>

      <footer className="foot">
        <span>⚠️ Information uniquement, pas un avis juridique. Seul le texte arabe publié au JORT fait foi.</span>
        <span dir="rtl">للإعلام فقط، وليس استشارة قانونية. النص العربي المنشور بالرائد الرسمي هو المعتمد.</span>
      </footer>

      {open && <ArticleModal {...open} onClose={() => setOpen(null)} />}
    </div>
  );
}
