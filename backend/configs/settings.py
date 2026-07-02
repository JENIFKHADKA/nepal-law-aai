# ============================================================
# backend/configs/settings.py
# Central configuration for the entire system
# ============================================================

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict

# ── Project Root ──────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
CHROMA_DB_DIR = str(ROOT_DIR / "chroma_db")
LOGS_DIR = ROOT_DIR / "logs"
EXPORTS_DIR = ROOT_DIR / "exports"


# ── LLM Configuration ────────────────────────────────────
@dataclass
class LLMConfig:
    # Default model — change this to switch models
    model_name: str = "qwen2.5:7b"

    # All supported models (must be pulled in Ollama)
    supported_models: List[str] = field(default_factory=lambda: [
        "qwen2.5:7b",
        "mistral:7b",
        "llama3.1:8b",
        "gemma2:9b",
    ])

    temperature: float = 0.0          # 0 = deterministic (best for legal)
    max_tokens: int = 2048
    streaming: bool = True
    ollama_base_url: str = "http://localhost:11434"


# ── Embedding Configuration ───────────────────────────────
@dataclass
class EmbeddingConfig:
    # Multilingual model — supports English + Nepali
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Alternative: faster but English-only
    # model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Alternative: larger, higher quality
    # model_name: str = "sentence-transformers/all-mpnet-base-v2"

    device: str = "cuda"              # "cuda" for GPU, "cpu" for CPU
    batch_size: int = 32


# ── Reranker Configuration ────────────────────────────────
@dataclass
class RerankerConfig:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 4                    # Final chunks after reranking
    device: str = "cuda"


# ── Chunking Configuration ────────────────────────────────
@dataclass
class ChunkingConfig:
    chunk_size: int = 800
    chunk_overlap: int = 150
    min_chunk_size: int = 100         # Discard chunks smaller than this


# ── Retrieval Configuration ───────────────────────────────
@dataclass
class RetrievalConfig:
    dense_top_k: int = 10             # Dense retrieval candidates
    bm25_top_k: int = 10             # BM25 retrieval candidates
    final_top_k: int = 4             # After reranking
    hybrid_alpha: float = 0.5        # 0.0=BM25 only, 1.0=dense only


# ── Law Category Collections ──────────────────────────────
LAW_COLLECTIONS: Dict[str, Dict] = {
    "constitution": {
        "collection_name": "nepal_constitution",
        "display_name": "Constitution of Nepal",
        "data_dir": str(DATA_DIR / "constitution"),
        "icon": "📜",
        "description": "Fundamental law of Nepal (2015)",
        "color": "#C41E3A",
    },
    "traffic": {
        "collection_name": "nepal_traffic_law",
        "display_name": "Traffic Laws",
        "data_dir": str(DATA_DIR / "traffic"),
        "icon": "🚦",
        "description": "Motor Vehicles & Transport Act",
        "color": "#FF8C00",
    },
    "cyber": {
        "collection_name": "nepal_cyber_law",
        "display_name": "Cyber Laws",
        "data_dir": str(DATA_DIR / "cyber"),
        "icon": "💻",
        "description": "Electronic Transactions Act & IT laws",
        "color": "#0066CC",
    },
    "criminal": {
        "collection_name": "nepal_criminal_code",
        "display_name": "Criminal Code",
        "data_dir": str(DATA_DIR / "criminal"),
        "icon": "⚖️",
        "description": "National Penal Code of Nepal",
        "color": "#4A0E8F",
    },
}

# ── Singleton Instances ───────────────────────────────────
llm_config = LLMConfig()
embedding_config = EmbeddingConfig()
reranker_config = RerankerConfig()
chunking_config = ChunkingConfig()
retrieval_config = RetrievalConfig()
