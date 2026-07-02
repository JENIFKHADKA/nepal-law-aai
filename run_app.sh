#!/bin/bash
echo "============================================"
echo "  Nepal Legal Intelligence System"
echo "============================================"
echo ""

# Activate venv
source venv/bin/activate

echo "[Step 1] Make sure Ollama is running:"
echo "  ollama run qwen2.5:7b"
echo ""

echo "[Step 2] Running ingestion..."
python backend/ingestion/ingest.py --category constitution

echo ""
echo "[Step 3] Launching Streamlit app..."
streamlit run frontend/app.py
