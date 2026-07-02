@echo off
echo ============================================
echo   Nepal Legal Intelligence System
echo ============================================
echo.

:: Activate virtual environment
call venv\Scripts\activate.bat

echo [1/3] Starting Ollama model check...
echo Make sure Ollama is running: ollama run qwen2.5:7b
echo.

echo [2/3] Running ingestion (constitution only)...
python backend\ingestion\ingest.py --category constitution
echo.

echo [3/3] Launching Streamlit app...
streamlit run frontend\app.py

pause
