# React frontend (Vite + React 18)

Tabs: **Poser une question** (RAG answer in the question's language, clickable `[code, art. N]` citations,
Arabizi shown "read as" Arabic script), **Rechercher** (hybrid search, no LLM), **Constitution 2014 ↔ 2022**
(side by side), **Lire un article**. Arabic is shown right-to-left as the authentic text, French as the
*traduction informative*.

- `dist/` is the production build, served by the FastAPI backend (`src/api/main.py`) at http://localhost:8000.
- Windows: double-click `run_app.bat` in the project root.

Development (Node.js 18+): `npm install`, `npm run dev` (http://localhost:5173, `/api` proxied to :8000), `npm run build`.
