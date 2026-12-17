@echo off
rem Double-click to start the MrLawful web app; it opens http://localhost:7860 in your browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo MrLawful is not installed yet. Follow the "Run it" steps in README.md first.
  pause
  exit /b 1
)
echo Starting MrLawful (loading the models takes about 30 seconds)...
".venv\Scripts\python.exe" -m app.server
pause
