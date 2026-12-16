@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
echo Retraining the model on Kaggle (about 30-60 min). Progress: retrain_log.txt
".venv\Scripts\python.exe" scripts\kaggle_retrain.py > retrain_log.txt 2>&1
echo Finished. >> retrain_log.txt
type retrain_log.txt
pause
