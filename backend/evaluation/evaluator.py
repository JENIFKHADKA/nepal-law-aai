# ============================================================
# backend/evaluation/evaluator.py
# RAG pipeline evaluation and metrics
# ============================================================

import sys
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import re

sys.path.append(str(Path(__file__).parent.parent.parent))

from loguru import logger
from backend.configs.settings import ROOT_DIR


@dataclass
class QueryEvaluation:
    """Result of evaluating a single query-answer pair."""
    query: str
    answer: str
    num_sources: int
    citations_found: List[str]
    grounding_score: float
    hallucination_detected: bool
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def answer_length(self) -> int:
        return len(self.answer.split())

    @property
    def citation_count(self) -> int:
        return len(self.citations_found)

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "answer_length_words": self.answer_length,
            "num_sources": self.num_sources,
            "citation_count": self.citation_count,
            "citations": self.citations_found,
            "grounding_score": round(self.grounding_score, 3),
            "hallucination_detected": self.hallucination_detected,
            "retrieval_time_ms": round(self.retrieval_time_ms, 1),
            "generation_time_ms": round(self.generation_time_ms, 1),
            "total_time_ms": round(self.total_time_ms, 1),
            "timestamp": self.timestamp,
        }


class RAGEvaluator:
    """
    Evaluates the RAG pipeline across multiple dimensions:

    1. Retrieval Quality
       - How many sources retrieved
       - Source diversity (different pages/articles)

    2. Grounding Quality
       - Grounding score from safety validator
       - Citation coverage

    3. Answer Quality
       - Length and detail
       - Hallucination rate

    4. Performance
       - Retrieval latency
       - Generation latency
       - End-to-end latency
    """

    def __init__(self):
        self.evaluations: List[QueryEvaluation] = []
        self.export_dir = ROOT_DIR / "exports"
        self.export_dir.mkdir(exist_ok=True)

    def record(self, evaluation: QueryEvaluation):
        """Record a query evaluation."""
        self.evaluations.append(evaluation)
        logger.debug(f"Evaluation recorded: grounding={evaluation.grounding_score:.2f}")

    def compute_summary(self) -> Dict:
        """Compute aggregate metrics across all evaluations."""
        if not self.evaluations:
            return {"error": "No evaluations recorded yet"}

        evals = self.evaluations

        return {
            "total_queries": len(evals),
            "average_grounding_score": round(
                sum(e.grounding_score for e in evals) / len(evals), 3
            ),
            "hallucination_rate": round(
                sum(1 for e in evals if e.hallucination_detected) / len(evals), 3
            ),
            "average_sources_retrieved": round(
                sum(e.num_sources for e in evals) / len(evals), 1
            ),
            "average_citations_per_query": round(
                sum(e.citation_count for e in evals) / len(evals), 1
            ),
            "average_answer_length_words": round(
                sum(e.answer_length for e in evals) / len(evals), 0
            ),
            "average_total_time_ms": round(
                sum(e.total_time_ms for e in evals) / len(evals), 1
            ),
            "average_retrieval_time_ms": round(
                sum(e.retrieval_time_ms for e in evals) / len(evals), 1
            ),
            "average_generation_time_ms": round(
                sum(e.generation_time_ms for e in evals) / len(evals), 1
            ),
            "queries_with_citations": sum(1 for e in evals if e.citation_count > 0),
        }

    def export_to_json(self, filename: Optional[str] = None) -> str:
        """Export all evaluations to JSON file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_{timestamp}.json"

        filepath = self.export_dir / filename
        data = {
            "summary": self.compute_summary(),
            "evaluations": [e.to_dict() for e in self.evaluations],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.success(f"Evaluation exported to: {filepath}")
        return str(filepath)

    def get_grounding_distribution(self) -> Dict[str, int]:
        """Categorize queries by grounding score range."""
        if not self.evaluations:
            return {}

        ranges = {
            "High (0.8-1.0)": 0,
            "Medium (0.5-0.8)": 0,
            "Low (0.3-0.5)": 0,
            "Very Low (0-0.3)": 0,
        }

        for e in self.evaluations:
            score = e.grounding_score
            if score >= 0.8:
                ranges["High (0.8-1.0)"] += 1
            elif score >= 0.5:
                ranges["Medium (0.5-0.8)"] += 1
            elif score >= 0.3:
                ranges["Low (0.3-0.5)"] += 1
            else:
                ranges["Very Low (0-0.3)"] += 1

        return ranges


# ── Singleton evaluator (shared across session) ───────────
_evaluator_instance: Optional[RAGEvaluator] = None


def get_evaluator() -> RAGEvaluator:
    """Get or create the global evaluator instance."""
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = RAGEvaluator()
    return _evaluator_instance
