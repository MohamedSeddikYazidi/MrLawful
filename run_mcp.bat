@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set CHROMA_DIR=data\chroma_v2
set BM25_DIR=data\bm25_v2
".venv\Scripts\python.exe" -m src.mcp_server.server
