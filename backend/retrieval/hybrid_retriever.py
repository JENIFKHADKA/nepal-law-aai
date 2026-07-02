# ============================================================
# backend/retrieval/hybrid_retriever.py
# Hybrid retrieval: Dense + BM25 + Reranking
# ============================================================

import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
#from langchain.schema import Document
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from backend.configs.settings import retrieval_config, reranker_config


# ── Reranker ──────────────────────────────────────────────
class LegalReranker:
    """
    Cross-encoder reranker for legal documents.

    Takes retrieved candidates and reorders them by
    relevance to the query. Much more accurate than
    cosine similarity alone.
    """

    def __init__(self):
        logger.info(f"Loading reranker: {reranker_config.model_name}")
        self.model = CrossEncoder(
            reranker_config.model_name,
            device=reranker_config.device,
        )
        logger.success("Reranker loaded")

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = None,
    ) -> List[Tuple[Document, float]]:
        """
        Rerank documents by relevance to query.

        Returns list of (document, score) tuples, sorted by score.
        """
        if not documents:
            return []

        top_k = top_k or reranker_config.top_k

        # Prepare query-document pairs
        pairs = [(query, doc.page_content) for doc in documents]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Sort by score descending
        ranked = sorted(
            zip(documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        # Add rerank score to metadata
        results = []
        for doc, score in ranked[:top_k]:
            doc.metadata["rerank_score"] = float(score)
            results.append((doc, float(score)))

        return results


# ── BM25 Retriever ────────────────────────────────────────
class BM25Retriever:
    """
    BM25 keyword-based retriever.

    Excellent for exact legal term matching like
    specific article numbers or legal phrases.
    """

    def __init__(self, documents: List[Document]):
        self.documents = documents
        tokenized = [
            doc.page_content.lower().split()
            for doc in documents
        ]
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index built with {len(documents)} documents")

    def retrieve(self, query: str, top_k: int = 10) -> List[Document]:
        """Retrieve documents using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include relevant results
                doc = self.documents[idx]
                doc.metadata["bm25_score"] = float(scores[idx])
                results.append(doc)

        return results


# ── Hybrid Retriever ──────────────────────────────────────
class HybridRetriever:
    """
    Main retrieval system combining:
    1. Dense vector search (semantic similarity)
    2. BM25 keyword search (exact term matching)
    3. Cross-encoder reranking (precision improvement)

    This triple-layer approach gives much better results
    than any single method alone.
    """

    def __init__(
        self,
        vectorstore: Chroma,
        all_documents: List[Document],
        reranker: Optional[LegalReranker] = None,
    ):
        self.vectorstore = vectorstore
        self.bm25 = BM25Retriever(all_documents)
        self.reranker = reranker
        logger.info("HybridRetriever initialized")

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        metadata_filter: Optional[Dict] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Full hybrid retrieval pipeline.

        Steps:
        1. Dense retrieval (semantic)
        2. BM25 retrieval (keyword)
        3. Reciprocal Rank Fusion (merge results)
        4. Reranking (precision)

        Args:
            query: User question
            top_k: Final number of results
            metadata_filter: Optional filter (e.g., {"law_category": "constitution"})

        Returns:
            List of (Document, score) tuples
        """
        top_k = top_k or retrieval_config.final_top_k
        dense_k = retrieval_config.dense_top_k
        bm25_k = retrieval_config.bm25_top_k

        # ── Step 1: Dense retrieval ───────────────────────
        search_kwargs = {"k": dense_k}
        if metadata_filter:
            search_kwargs["filter"] = metadata_filter

        dense_docs = self.vectorstore.similarity_search_with_score(
            query, **search_kwargs
        )
        dense_results = [(doc, score) for doc, score in dense_docs]
        logger.debug(f"Dense retrieval: {len(dense_results)} results")

        # ── Step 2: BM25 retrieval ────────────────────────
        bm25_docs = self.bm25.retrieve(query, top_k=bm25_k)
        bm25_results = [(doc, 0.0) for doc in bm25_docs]
        logger.debug(f"BM25 retrieval: {len(bm25_results)} results")

        # ── Step 3: Reciprocal Rank Fusion ───────────────
        fused = self._reciprocal_rank_fusion(
            dense_results, bm25_results
        )

        # Deduplicate by content
        seen = set()
        unique_docs = []
        for doc, score in fused:
            content_key = doc.page_content[:100]
            if content_key not in seen:
                seen.add(content_key)
                unique_docs.append((doc, score))

        logger.debug(f"After fusion & dedup: {len(unique_docs)} results")

        # ── Step 4: Reranking ─────────────────────────────
        if self.reranker and len(unique_docs) > 0:
            docs_only = [doc for doc, _ in unique_docs]
            reranked = self.reranker.rerank(query, docs_only, top_k=top_k)
            logger.debug(f"After reranking: {len(reranked)} results")
            return reranked

        # If no reranker, just return top_k
        return unique_docs[:top_k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Document, float]],
        bm25_results: List[Tuple[Document, float]],
        k: int = 60,
    ) -> List[Tuple[Document, float]]:
        """
        Combine dense and BM25 results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) across all rankings.
        This is a proven method for combining multiple ranked lists.
        """
        doc_scores: Dict[str, float] = {}
        doc_objects: Dict[str, Document] = {}

        def get_doc_id(doc: Document) -> str:
            return doc.page_content[:100]  # Use first 100 chars as ID

        # Score from dense results
        for rank, (doc, _) in enumerate(dense_results):
            doc_id = get_doc_id(doc)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))
            doc_objects[doc_id] = doc

        # Score from BM25 results
        for rank, (doc, _) in enumerate(bm25_results):
            doc_id = get_doc_id(doc)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))
            doc_objects[doc_id] = doc

        # Sort by fused score
        sorted_ids = sorted(doc_scores, key=doc_scores.get, reverse=True)

        return [
            (doc_objects[doc_id], doc_scores[doc_id])
            for doc_id in sorted_ids
        ]

    def retrieve_simple(self, query: str, top_k: int = 4) -> List[Document]:
        """Convenience method — returns just Documents."""
        results = self.retrieve(query, top_k=top_k)
        return [doc for doc, _ in results]
