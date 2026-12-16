@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set HF_HUB_OFFLINE=1
echo Running tests, the not-found check and 4 real questions. Output: checks_log.txt (5-10 min)
(
echo ===== 1. TESTS
".venv\Scripts\python.exe" -m pytest -q
echo ===== 2. NOT-IN-CORPUS CHECK ^(6 trap questions, needs the Groq key^)
".venv\Scripts\python.exe" -m src.evaluation.run_eval --run_name abstention --modes hybrid
echo ===== 3. FOUR QUESTION STYLES
".venv\Scripts\python.exe" -m src.rag.cli "Mon employeur peut-il me licencier sans préavis ?"
".venv\Scripts\python.exe" -m src.rag.cli "ما هي المدة القصوى للعمل في الأسبوع؟"
".venv\Scripts\python.exe" -m src.rag.cli "مرتي تنجم تطلب الطلاق؟"
".venv\Scripts\python.exe" -m src.rag.cli "9adech men nhar 3otla 3andi fel 3am?"
echo ===== DONE
) > checks_log.txt 2>&1
echo Finished - see checks_log.txt
pause
