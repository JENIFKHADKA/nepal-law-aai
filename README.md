#  Nepal Legal Intelligence System

> An advanced, fully-local AI-powered legal assistant for Nepal's legal framework.  
> Built as a BE Computer Engineering Minor Project at Pulchowk Campus, Tribhuvan University.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3C3C?style=flat&logo=langchain)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-orange?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=flat&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

##  What This Is

A production-grade, **completely local** AI legal assistant that answers questions about Nepal's laws using:

- **No internet required** after initial setup
- **No API costs** — runs on your own GPU
- **No data sent externally** — fully private

It goes far beyond a basic RAG chatbot by implementing a **6-agent LangGraph pipeline**, **hybrid BM25 + dense retrieval**, **cross-encoder reranking**, **hallucination validation**, and a **professional dark-themed UI**.

##  Project Structure
nepal-law-ai/
│
├── data/                          ← Place your PDF files here
│   ├── constitution/              ← nepal_constitution.pdf
│   ├── traffic/
│   ├── cyber/
│   └── criminal/
│
├── backend/
│   ├── configs/settings.py        ← Central configuration
│   ├── prompts/templates.py       ← All LLM prompt templates
│   ├── ingestion/ingest.py        ← PDF parser + embedding pipeline
│   ├── embeddings/embedder.py     ← Multilingual embedding model
│   ├── vectorstore/store.py       ← ChromaDB manager
│   ├── retrieval/hybrid_retriever.py  ← Dense + BM25 + Reranking
│   ├── agents/orchestrator.py     ← LangGraph 6-agent pipeline
│   ├── evaluation/evaluator.py    ← RAG quality metrics
│   ├── utils/helpers.py           ← Language detection, utilities
│   └── api/server.py              ← FastAPI REST API
│
├── frontend/
│   └── app.py                     ← Streamlit UI (main app)
│
├── requirements.txt
├── README.md
├── run_app.bat                    ← Windows launcher
└── run_app.sh                     ← Linux/Mac launcher


##  Quick Start

### Prerequisites
- Python 3.10+
- Git
- [Ollama](https://ollama.ai) installed
- NVIDIA GPU recommended (RTX 4060 or equivalent) — CPU works but is slower

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/nepal-law-ai.git
cd nepal-law-ai
```

### 2. Create and activate virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / Mac
python3 -m venv venv

source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Pull the AI model

```bash
ollama pull qwen2.5:7b
```

### 5. Add your PDF documents

Download the Nepal Constitution PDF and place it as data/constitution/nepal_constitution.pdf