# ============================================================
# backend/agents/orchestrator.py
# LangGraph multi-agent orchestration
# ============================================================

import sys
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, TypedDict, Annotated
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent.parent))

from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from backend.configs.settings import llm_config, LAW_COLLECTIONS
from backend.prompts.templates import (
    LEGAL_ANSWER_PROMPT,
    QUERY_REWRITE_PROMPT,
    CITATION_EXTRACT_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
    SIMPLIFICATION_PROMPT,
    NEPALI_LEGAL_PROMPT,
)
from backend.embeddings.embedder import get_embedding_model
from backend.vectorstore.store import VectorStoreManager
from backend.retrieval.hybrid_retriever import HybridRetriever, LegalReranker


# ── Agent State ───────────────────────────────────────────
class AgentState(TypedDict):
    """
    Shared state passed between all agents in the graph.
    Each agent reads from and writes to this state.
    """
    # Input
    original_question: str
    chat_history: List[Dict[str, str]]
    law_category: str
    language: str

    # After query rewriting
    rewritten_query: str

    # After retrieval
    retrieved_docs: List[Document]
    retrieval_scores: List[float]

    # After citation extraction
    citations: List[str]

    # After generation
    raw_answer: str

    # After safety check
    safety_passed: bool
    grounding_score: float
    hallucination_detected: bool

    # Final output
    final_answer: str
    simplified_answer: str
    sources: List[Dict]
    processing_steps: List[str]
    error: Optional[str]


# ── LLM Singleton ─────────────────────────────────────────
def get_llm(streaming: bool = False) -> ChatOllama:
    """Get configured Ollama LLM instance."""
    return ChatOllama(
        model=llm_config.model_name,
        temperature=llm_config.temperature,
        base_url=llm_config.ollama_base_url,
        num_predict=llm_config.max_tokens,
    )


# ── Individual Agents ─────────────────────────────────────

def query_rewriter_agent(state: AgentState) -> AgentState:
    """
    Agent 1: Query Rewriter

    Reformulates vague user questions into precise
    legal search queries for better retrieval.

    Example:
    "Can police take my keys?" →
    "Nepal traffic police authority to confiscate vehicle keys during violations"
    """
    logger.info("[Agent 1] Query Rewriter running...")
    state["processing_steps"].append("🔍 Rewriting query for legal precision...")

    question = state["original_question"]

    try:
        llm = get_llm()
        prompt = QUERY_REWRITE_PROMPT.format(question=question)
        response = llm.invoke(prompt)
        rewritten = response.content.strip()

        # Fallback: if rewriting failed or returned nothing useful
        if len(rewritten) < 5 or rewritten == question:
            rewritten = question

        state["rewritten_query"] = rewritten
        logger.info(f"  Original: {question}")
        logger.info(f"  Rewritten: {rewritten}")

    except Exception as e:
        logger.warning(f"Query rewriter failed: {e} — using original query")
        state["rewritten_query"] = question

    return state


def retriever_agent(state: AgentState) -> AgentState:
    """
    Agent 2: Hybrid Retriever

    Retrieves relevant legal chunks using:
    - Dense vector search (semantic)
    - BM25 keyword search
    - Cross-encoder reranking
    """
    logger.info("[Agent 2] Retriever Agent running...")
    state["processing_steps"].append("📚 Retrieving relevant legal sections...")

    query = state["rewritten_query"]
    category = state["law_category"]

    try:
        # Get collection name for this category
        if category not in LAW_COLLECTIONS:
            raise ValueError(f"Unknown law category: {category}")

        collection_name = LAW_COLLECTIONS[category]["collection_name"]

        # Load embedding model and vectorstore
        embeddings = get_embedding_model()
        store_manager = VectorStoreManager()
        vectorstore = store_manager.load_collection(collection_name, embeddings)

        if vectorstore is None:
            state["error"] = (
                f"No data found for '{category}'. "
                f"Please run ingestion first: python backend/ingestion/ingest.py --category {category}"
            )
            state["retrieved_docs"] = []
            state["retrieval_scores"] = []
            return state

        # Get all documents for BM25
        all_docs_result = vectorstore.get()
        all_documents = [
            Document(
                page_content=content,
                metadata=meta,
            )
            for content, meta in zip(
                all_docs_result["documents"],
                all_docs_result["metadatas"],
            )
        ]

        # Build hybrid retriever with reranker
        reranker = LegalReranker()
        hybrid = HybridRetriever(
            vectorstore=vectorstore,
            all_documents=all_documents,
            reranker=reranker,
        )

        # Retrieve
        results = hybrid.retrieve(query)

        docs = [doc for doc, _ in results]
        scores = [score for _, score in results]

        state["retrieved_docs"] = docs
        state["retrieval_scores"] = scores
        logger.info(f"  Retrieved {len(docs)} chunks")

    except Exception as e:
        logger.error(f"Retriever failed: {e}")
        state["error"] = f"Retrieval error: {str(e)}"
        state["retrieved_docs"] = []
        state["retrieval_scores"] = []

    return state


def citation_agent(state: AgentState) -> AgentState:
    """
    Agent 3: Citation Extractor

    Extracts legal citations (article numbers, sections)
    from retrieved documents.
    """
    logger.info("[Agent 3] Citation Agent running...")
    state["processing_steps"].append("📎 Extracting legal citations...")

    docs = state["retrieved_docs"]
    citations = []

    for doc in docs:
        # Extract from metadata
        article_ref = doc.metadata.get("article_reference", "")
        if article_ref and article_ref != "N/A":
            citations.append(article_ref)

        # Extract all_articles from metadata
        all_articles = doc.metadata.get("all_articles", "[]")
        try:
            # It's stored as string repr of list
            articles = eval(all_articles) if all_articles != "[]" else []
            citations.extend(articles)
        except Exception:
            pass

    # Deduplicate and clean
    citations = list(set(c for c in citations if c and len(c) > 2))

    state["citations"] = citations
    logger.info(f"  Extracted citations: {citations}")
    return state


def answer_generation_agent(state: AgentState) -> AgentState:
    """
    Agent 4: Answer Generator

    Generates grounded legal answer from retrieved context.
    Uses different prompts for English/Nepali.
    """
    logger.info("[Agent 4] Answer Generator running...")
    state["processing_steps"].append("💡 Generating legal answer...")

    if state.get("error") or not state["retrieved_docs"]:
        state["raw_answer"] = (
            state.get("error") or
            "I could not find relevant legal information to answer your question. "
            "Please make sure the relevant law documents have been ingested."
        )
        return state

    # Build context from retrieved docs
    context_parts = []
    for i, doc in enumerate(state["retrieved_docs"], 1):
        source = doc.metadata.get("source_document", "Unknown")
        page = doc.metadata.get("page_number", "?")
        article = doc.metadata.get("article_reference", "")
        article_str = f" [{article}]" if article and article != "N/A" else ""

        context_parts.append(
            f"[Source {i}: {source}, Page {page}{article_str}]\n"
            f"{doc.page_content}"
        )

    context = "\n\n---\n\n".join(context_parts)

    # Format chat history
    history_str = ""
    for msg in state.get("chat_history", [])[-4:]:  # Last 4 messages
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    try:
        llm = get_llm()

        if state.get("language") == "nepali":
            prompt = NEPALI_LEGAL_PROMPT.format(
                context=context,
                question=state["original_question"],
            )
        else:
            prompt = LEGAL_ANSWER_PROMPT.format(
                context=context,
                chat_history=history_str or "No previous conversation.",
                question=state["original_question"],
            )

        response = llm.invoke(prompt)
        state["raw_answer"] = response.content.strip()

    except Exception as e:
        logger.error(f"Answer generation failed: {e}")
        state["raw_answer"] = f"Error generating answer: {str(e)}"
        state["error"] = str(e)

    return state


def safety_validation_agent(state: AgentState) -> AgentState:
    """
    Agent 5: Safety & Hallucination Validator

    Checks if the generated answer is properly grounded
    in the retrieved context.

    Assigns:
    - safety_passed: bool
    - grounding_score: float (0.0 - 1.0)
    - hallucination_detected: bool
    """
    logger.info("[Agent 5] Safety Validator running...")
    state["processing_steps"].append("🛡️ Validating answer safety...")

    answer = state.get("raw_answer", "")
    docs = state.get("retrieved_docs", [])

    if not answer or not docs:
        state["safety_passed"] = True
        state["grounding_score"] = 0.0
        state["hallucination_detected"] = False
        return state

    context = " ".join([doc.page_content[:300] for doc in docs])

    try:
        llm = get_llm()
        prompt = HALLUCINATION_CHECK_PROMPT.format(
            answer=answer[:1000],
            context=context[:2000],
        )
        response = llm.invoke(prompt)
        result_text = response.content.strip()

        # Parse JSON response
        json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            hallucination = result.get("hallucination_detected", False)
            grounding = float(result.get("overall_grounding_score", 0.7))
        else:
            hallucination = False
            grounding = 0.7

        state["hallucination_detected"] = hallucination
        state["grounding_score"] = grounding
        state["safety_passed"] = not hallucination and grounding > 0.3

        logger.info(
            f"  Grounding score: {grounding:.2f} | "
            f"Hallucination: {hallucination} | "
            f"Passed: {state['safety_passed']}"
        )

    except Exception as e:
        logger.warning(f"Safety check failed: {e} — defaulting to pass")
        state["safety_passed"] = True
        state["grounding_score"] = 0.7
        state["hallucination_detected"] = False

    return state


def response_composer_agent(state: AgentState) -> AgentState:
    """
    Agent 6: Final Response Composer

    Assembles the final structured response including:
    - Main answer
    - Citations
    - Sources metadata
    - Simplified explanation
    """
    logger.info("[Agent 6] Response Composer running...")
    state["processing_steps"].append("✅ Composing final response...")

    answer = state.get("raw_answer", "")

    # If hallucination detected, add warning
    if state.get("hallucination_detected"):
        answer = (
            "⚠️ **Note: The AI detected potential uncertainty in this answer. "
            "Please verify with official legal sources.**\n\n" + answer
        )

    # Compose sources list
    sources = []
    for i, (doc, score) in enumerate(
        zip(
            state.get("retrieved_docs", []),
            state.get("retrieval_scores", []),
        ),
        1,
    ):
        sources.append({
            "rank": i,
            "content": doc.page_content,
            "source_document": doc.metadata.get("source_document", "Unknown"),
            "page_number": doc.metadata.get("page_number", "?"),
            "article_reference": doc.metadata.get("article_reference", "N/A"),
            "chapter": doc.metadata.get("chapter", "N/A"),
            "law_category": doc.metadata.get("law_category", "N/A"),
            "rerank_score": doc.metadata.get("rerank_score", score),
        })

    state["final_answer"] = answer
    state["sources"] = sources

    logger.success("Response composed successfully")
    return state


# ── Build LangGraph ───────────────────────────────────────
def build_agent_graph() -> StateGraph:
    """
    Build the multi-agent LangGraph workflow.

    Graph flow:
    start → query_rewriter → retriever → citation → generator → safety → composer → end
    """
    graph = StateGraph(AgentState)

    # Add all agent nodes
    graph.add_node("query_rewriter", query_rewriter_agent)
    graph.add_node("retriever", retriever_agent)
    graph.add_node("citation_extractor", citation_agent)
    graph.add_node("answer_generator", answer_generation_agent)
    graph.add_node("safety_validator", safety_validation_agent)
    graph.add_node("response_composer", response_composer_agent)

    # Define the workflow edges (sequential pipeline)
    graph.set_entry_point("query_rewriter")
    graph.add_edge("query_rewriter", "retriever")
    graph.add_edge("retriever", "citation_extractor")
    graph.add_edge("citation_extractor", "answer_generator")
    graph.add_edge("answer_generator", "safety_validator")
    graph.add_edge("safety_validator", "response_composer")
    graph.add_edge("response_composer", END)

    return graph.compile()


# ── Main Interface ────────────────────────────────────────
class LegalIntelligenceSystem:
    """
    Main interface for the Nepal Legal Intelligence System.
    Wraps the LangGraph multi-agent pipeline.
    """

    def __init__(self):
        self.graph = build_agent_graph()
        logger.success("LegalIntelligenceSystem initialized")

    def query(
        self,
        question: str,
        law_category: str = "constitution",
        chat_history: Optional[List[Dict]] = None,
        language: str = "english",
    ) -> Dict[str, Any]:
        """
        Process a legal question through the full agent pipeline.

        Args:
            question: User's legal question
            law_category: Which law collection to search
            chat_history: Previous conversation messages
            language: "english" or "nepali"

        Returns:
            Dict with final_answer, sources, citations, grounding_score, etc.
        """
        initial_state: AgentState = {
            "original_question": question,
            "chat_history": chat_history or [],
            "law_category": law_category,
            "language": language,
            "rewritten_query": "",
            "retrieved_docs": [],
            "retrieval_scores": [],
            "citations": [],
            "raw_answer": "",
            "safety_passed": True,
            "grounding_score": 0.0,
            "hallucination_detected": False,
            "final_answer": "",
            "simplified_answer": "",
            "sources": [],
            "processing_steps": [],
            "error": None,
        }

        logger.info(f"Processing query: '{question}' | Category: {law_category}")

        try:
            final_state = self.graph.invoke(initial_state)
            return final_state
        except Exception as e:
            logger.error(f"Agent pipeline failed: {e}")
            return {
                **initial_state,
                "final_answer": f"System error: {str(e)}",
                "error": str(e),
            }
