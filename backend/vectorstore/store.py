# ============================================================
# backend/vectorstore/store.py
# ChromaDB vector store management
# ============================================================

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from loguru import logger

sys.path.append(str(Path(__file__).parent.parent.parent))

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain.embeddings.base import Embeddings

from backend.configs.settings import CHROMA_DB_DIR, LAW_COLLECTIONS


class VectorStoreManager:
    """
    Manages ChromaDB collections for all law categories.

    Each law category (constitution, traffic, cyber, criminal)
    gets its own ChromaDB collection.
    """

    def __init__(self):
        self.persist_dir = CHROMA_DB_DIR
        self._stores: Dict[str, Chroma] = {}
        logger.info(f"VectorStoreManager initialized | DB: {CHROMA_DB_DIR}")

    def create_collection(
        self,
        collection_name: str,
        documents: List[Document],
        embeddings: Embeddings,
    ) -> Chroma:
        """
        Create (or overwrite) a ChromaDB collection.

        Args:
            collection_name: Name of the ChromaDB collection
            documents: List of LangChain Document objects
            embeddings: Embedding model instance

        Returns:
            Chroma vectorstore instance
        """
        logger.info(
            f"Creating collection '{collection_name}' "
            f"with {len(documents)} documents..."
        )

        # Delete existing collection if it exists
        try:
            existing = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=embeddings,
                collection_name=collection_name,
            )
            existing.delete_collection()
            logger.info(f"Deleted existing collection: {collection_name}")
        except Exception:
            pass  # Collection didn't exist — that's fine

        # Create new collection in batches (avoid memory issues)
        batch_size = 100
        vectorstore = None

        for i in range(0, len(documents), batch_size):
            batch = documents[i: i + batch_size]

            if vectorstore is None:
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=self.persist_dir,
                    collection_name=collection_name,
                )
            else:
                vectorstore.add_documents(batch)

            logger.info(
                f"  Stored batch {i//batch_size + 1} "
                f"({min(i + batch_size, len(documents))}/{len(documents)})"
            )

        self._stores[collection_name] = vectorstore
        logger.success(f"Collection '{collection_name}' created successfully")
        return vectorstore

    def load_collection(
        self,
        collection_name: str,
        embeddings: Embeddings,
    ) -> Optional[Chroma]:
        """
        Load an existing ChromaDB collection.

        Returns None if collection doesn't exist.
        """
        # Return cached if already loaded
        if collection_name in self._stores:
            return self._stores[collection_name]

        try:
            store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=embeddings,
                collection_name=collection_name,
            )

            # Verify it has documents
            count = store._collection.count()
            if count == 0:
                logger.warning(f"Collection '{collection_name}' is empty")
                return None

            self._stores[collection_name] = store
            logger.info(
                f"Loaded collection '{collection_name}' | {count} vectors"
            )
            return store

        except Exception as e:
            logger.warning(f"Could not load collection '{collection_name}': {e}")
            return None

    def get_collection_stats(self, collection_name: str, embeddings: Embeddings) -> Dict:
        """Get statistics for a collection."""
        store = self.load_collection(collection_name, embeddings)
        if store is None:
            return {"status": "not_found", "count": 0}

        count = store._collection.count()
        return {
            "status": "ready",
            "collection_name": collection_name,
            "document_count": count,
        }

    def get_all_stats(self, embeddings: Embeddings) -> Dict[str, Dict]:
        """Get stats for all law category collections."""
        stats = {}
        for category_key, config in LAW_COLLECTIONS.items():
            collection_name = config["collection_name"]
            stats[category_key] = self.get_collection_stats(
                collection_name, embeddings
            )
        return stats
