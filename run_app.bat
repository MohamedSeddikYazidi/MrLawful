@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set HF_HUB_OFFLINE=1
set CHROMA_DIR=data\chroma_v2
set BM25_DIR=data\bm25_v2
".venv\Scripts\python.exe" -c "import fastapi" 2>nul || ".venv\Scripts\python.exe" -m pip install -q fastapi uvicorn
if not exist "data\chroma_v2\chroma.sqlite3" (
  echo First run: building a fresh search index ^(5-10 min, only once^)...
  ".venv\Scripts\python.exe" scripts\ingest_all.py > reindex_log.txt 2>&1
)
echo Starting... the browser opens in a few seconds. Keep this window open; close it to stop.
start "" cmd /c "timeout /t 15 >nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m src.api.main
pause
