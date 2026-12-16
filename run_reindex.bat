@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set HF_HUB_OFFLINE=1
set CHROMA_DIR=data\chroma_v2
set BM25_DIR=data\bm25_v2
echo Rebuilding the search index from scratch (5-10 min). Output: reindex_log.txt
(
echo ===== REBUILD
".venv\Scripts\python.exe" scripts\ingest_all.py
echo ===== CHECK
".venv\Scripts\python.exe" -m src.evaluation.run_eval --run_name pc_check --modes vector hybrid --no-abstention
echo ===== DONE
) > reindex_log.txt 2>&1
echo Finished - see reindex_log.txt
pause
