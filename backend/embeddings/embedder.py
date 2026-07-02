# ============================================================
# backend/embeddings/embedder.py
# Embedding model management (multilingual support)
# ============================================================

import sys
from pathlib import Path
from functools import lru_cache
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent.parent))

#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from backend.configs.settings import embedding_config


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load and cache the embedding model.

    Uses @lru_cache so the model is only loaded once,
    even if called multiple times.

    The multilingual model (paraphrase-multilingual-MiniLM-L12-v2)
    supports both English and Nepali text.
    """
    logger.info(f"Loading embedding model: {embedding_config.model_name}")

    model = HuggingFaceEmbeddings(
        model_name=embedding_config.model_name,
        model_kwargs={
            "device": embedding_config.device,
        },
        encode_kwargs={
            "normalize_embeddings": True,   # Cosine similarity ready
            "batch_size": embedding_config.batch_size,
        },
    )

    logger.success(f"Embedding model loaded: {embedding_config.model_name}")
    return model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts. Returns list of vectors."""
    model = get_embedding_model()
    return model.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    """Embed a single query text."""
    model = get_embedding_model()
    return model.embed_query(query)
