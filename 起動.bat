@echo off
chcp 65001 > nul
title 株価AI分析 Streamlit App
cd /d "%~dp0"
echo Streamlit アプリを起動しています...
start http://localhost:8501
python -m streamlit run app.py --server.port 8501 --server.headless true
pause
