# ============================================================
# backend/api/server.py
# FastAPI REST API for Nepal Legal Intelligence System
# ============================================================

import sys
import time
from pathlib import Path
from typing import Optional, List, Dict

sys.path.append(str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

from backend.agents.orchestrator import LegalIntelligenceSystem
from backend.configs.settings import LAW_COLLECTIONS, llm_config
from backend.evaluation.evaluator import get_evaluator, QueryEvaluation
from backend.vectorstore.store import VectorStoreManager
from backend.embeddings.embedder import get_embedding_model

# ── App Setup ─────────────────────────────────────────────
app = FastAPI(
    title="Nepal Legal Intelligence System API",
    description="Advanced AI-powered legal assistant for Nepal's legal system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── System Instance ───────────────────────────────────────
legal_system = LegalIntelligenceSystem()


# ── Request/Response Models ───────────────────────────────
class QueryRequest(BaseModel):
    question: str
    law_category: str = "constitution"
    chat_history: List[Dict] = []
    language: str = "english"


class QueryResponse(BaseModel):
    final_answer: str
    sources: List[Dict]
    citations: List[str]
    grounding_score: float
    hallucination_detected: bool
    rewritten_query: str
    processing_steps: List[str]
    response_time_ms: float


# ── Endpoints ─────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Nepal Legal Intelligence System",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model": llm_config.model_name}


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """Main legal query endpoint."""
    start = time.time()

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = legal_system.query(
        question=request.question,
        law_category=request.law_category,
        chat_history=request.chat_history,
        language=request.language,
    )

    elapsed = (time.time() - start) * 1000

    # Record evaluation
    evaluator = get_evaluator()
    evaluator.record(QueryEvaluation(
        query=request.question,
        answer=result.get("final_answer", ""),
        num_sources=len(result.get("sources", [])),
        citations_found=result.get("citations", []),
        grounding_score=result.get("grounding_score", 0.0),
        hallucination_detected=result.get("hallucination_detected", False),
        retrieval_time_ms=0.0,
        generation_time_ms=0.0,
        total_time_ms=elapsed,
    ))

    return QueryResponse(
        final_answer=result.get("final_answer", ""),
        sources=result.get("sources", []),
        citations=result.get("citations", []),
        grounding_score=result.get("grounding_score", 0.0),
        hallucination_detected=result.get("hallucination_detected", False),
        rewritten_query=result.get("rewritten_query", request.question),
        processing_steps=result.get("processing_steps", []),
        response_time_ms=elapsed,
    )


@app.get("/categories")
def get_categories():
    """Get all available law categories."""
    return {
        key: {
            "display_name": val["display_name"],
            "description": val["description"],
            "icon": val["icon"],
        }
        for key, val in LAW_COLLECTIONS.items()
    }


@app.get("/stats")
def get_stats():
    """Get system statistics."""
    embeddings = get_embedding_model()
    store = VectorStoreManager()
    collection_stats = store.get_all_stats(embeddings)
    eval_summary = get_evaluator().compute_summary()

    return {
        "collections": collection_stats,
        "evaluation": eval_summary,
        "model": llm_config.model_name,
    }


@app.get("/evaluation/summary")
def get_evaluation_summary():
    """Get evaluation metrics summary."""
    return get_evaluator().compute_summary()


# ── Run Server ────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
