# ============================================================
# backend/ingestion/ingest.py
# Advanced PDF ingestion with metadata extraction
# ============================================================

import re
import sys
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
from loguru import logger

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.configs.settings import (
    LAW_COLLECTIONS,
    chunking_config,
    ROOT_DIR,
)
from backend.embeddings.embedder import get_embedding_model
from backend.vectorstore.store import VectorStoreManager

# ── Setup Logging ─────────────────────────────────────────
logger.add(
    str(ROOT_DIR / "logs" / "ingestion.log"),
    rotation="10 MB",
    level="INFO",
)


# ── Article Pattern Detection ─────────────────────────────
ARTICLE_PATTERNS = [
    r"Article\s+(\d+[A-Za-z]?)",          # Article 17, Article 17A
    r"Art\.\s*(\d+[A-Za-z]?)",            # Art. 17
    r"Section\s+(\d+[A-Za-z]?)",          # Section 5
    r"Sec\.\s*(\d+[A-Za-z]?)",            # Sec. 5
    r"धारा\s+(\d+[A-Za-z]?)",             # Nepali: धारा १७
    r"दफा\s+(\d+[A-Za-z]?)",              # Nepali: दफा ५
]

CHAPTER_PATTERNS = [
    r"CHAPTER\s+([IVXLCDM]+|\d+)",        # CHAPTER III
    r"Chapter\s+([IVXLCDM]+|\d+)",        # Chapter 3
    r"PART\s+([IVXLCDM]+|\d+)",           # PART II
    r"भाग\s+(\d+[A-Za-z]?)",              # Nepali chapter
]


def extract_article_number(text: str) -> Optional[str]:
    """Extract the first article/section reference from text."""
    for pattern in ARTICLE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip()
    return None


def extract_chapter(text: str) -> Optional[str]:
    """Extract chapter/part reference from text."""
    for pattern in CHAPTER_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip()
    return None


def extract_all_articles(text: str) -> List[str]:
    """Extract all article references from a chunk of text."""
    found = []
    for pattern in ARTICLE_PATTERNS:
        matches = re.findall(pattern, text)
        for m in matches:
            found.append(m)
    return list(set(found))


def clean_text(text: str) -> str:
    """Normalize and clean extracted text."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove weird unicode artifacts
    text = text.encode('utf-8', errors='ignore').decode('utf-8')

    # Remove page headers/footers (common patterns)
    text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'Constitution of Nepal\s*\d*', '', text)

    # Remove hyphenated line breaks
    text = re.sub(r'-\s*\n\s*', '', text)

    return text.strip()


def is_duplicate(text: str, seen_hashes: set) -> bool:
    """Simple deduplication using text hash."""
    text_hash = hash(text[:200])  # Hash first 200 chars
    if text_hash in seen_hashes:
        return True
    seen_hashes.add(text_hash)
    return False


# ── Core PDF Parser ───────────────────────────────────────
def parse_pdf_with_metadata(
    pdf_path: str,
    law_category: str,
    source_name: str,
) -> List[Document]:
    """
    Parse PDF and extract text with rich metadata.

    Returns list of Document objects with metadata:
    - page_number
    - article_number
    - chapter
    - law_category
    - source_document
    """
    documents = []
    current_chapter = "Unknown"

    logger.info(f"Parsing PDF: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        logger.info(f"Total pages: {total_pages}")

        for page_num, page in enumerate(tqdm(pdf.pages, desc="Parsing pages"), start=1):
            # Extract text
            text = page.extract_text()
            if not text or len(text.strip()) < 50:
                continue  # Skip empty/near-empty pages

            # Clean text
            text = clean_text(text)

            # Detect chapter from this page
            detected_chapter = extract_chapter(text)
            if detected_chapter:
                current_chapter = detected_chapter

            # Detect article
            article = extract_article_number(text)

            # Build metadata
            metadata = {
                "page_number": page_num,
                "total_pages": total_pages,
                "article_reference": article or "N/A",
                "chapter": current_chapter,
                "law_category": law_category,
                "source_document": source_name,
                "all_articles": str(extract_all_articles(text)),
            }

            documents.append(Document(
                page_content=text,
                metadata=metadata,
            ))

    logger.success(f"Parsed {len(documents)} pages from {pdf_path}")
    return documents


# ── Advanced Chunker ──────────────────────────────────────
def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Chunk documents using legal-aware splitting.

    Strategy:
    1. Try to split at article boundaries
    2. Fall back to semantic splitter
    3. Preserve metadata in each chunk
    """
    logger.info("Chunking documents...")

    # Legal-aware separators: prefer splitting at article/section boundaries
    legal_separators = [
        "\nArticle ",
        "\nSection ",
        "\nPart ",
        "\nChapter ",
        "\nधारा ",
        "\nदफा ",
        "\n\n",
        "\n",
        " ",
        "",
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunking_config.chunk_size,
        chunk_overlap=chunking_config.chunk_overlap,
        separators=legal_separators,
        length_function=len,
    )

    chunks = []
    seen_hashes = set()

    for doc in tqdm(documents, desc="Chunking"):
        doc_chunks = splitter.split_documents([doc])

        for chunk in doc_chunks:
            # Skip tiny chunks
            if len(chunk.page_content) < chunking_config.min_chunk_size:
                continue

            # Deduplicate
            if is_duplicate(chunk.page_content, seen_hashes):
                continue

            # Re-extract article from chunk (might be more specific)
            chunk_article = extract_article_number(chunk.page_content)
            if chunk_article:
                chunk.metadata["article_reference"] = chunk_article

            # Add all article refs in this chunk
            chunk.metadata["all_articles"] = str(
                extract_all_articles(chunk.page_content)
            )

            chunks.append(chunk)

    logger.success(f"Created {len(chunks)} chunks after deduplication")
    return chunks


# ── Main Ingestion Function ───────────────────────────────
def ingest_law_category(category_key: str) -> bool:
    """
    Full ingestion pipeline for one law category.

    Steps:
    1. Find all PDFs in the category folder
    2. Parse each PDF with metadata
    3. Chunk documents
    4. Create embeddings
    5. Store in ChromaDB
    """
    if category_key not in LAW_COLLECTIONS:
        logger.error(f"Unknown category: {category_key}")
        return False

    config = LAW_COLLECTIONS[category_key]
    data_dir = Path(config["data_dir"])
    collection_name = config["collection_name"]

    # Find PDFs
    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {data_dir}")
        logger.info(f"Place your PDF files in: {data_dir}")
        return False

    logger.info(f"Found {len(pdf_files)} PDF(s) for category: {category_key}")

    all_chunks = []

    for pdf_path in pdf_files:
        # Parse PDF
        documents = parse_pdf_with_metadata(
            pdf_path=str(pdf_path),
            law_category=category_key,
            source_name=pdf_path.name,
        )

        # Chunk
        chunks = chunk_documents(documents)
        all_chunks.extend(chunks)
        logger.info(f"  {pdf_path.name}: {len(chunks)} chunks")

    if not all_chunks:
        logger.error("No chunks created!")
        return False

    # Get embedding model
    logger.info("Loading embedding model...")
    embeddings = get_embedding_model()

    # Store in ChromaDB
    logger.info(f"Storing in ChromaDB collection: {collection_name}")
    store_manager = VectorStoreManager()
    store_manager.create_collection(
        collection_name=collection_name,
        documents=all_chunks,
        embeddings=embeddings,
    )

    logger.success(
        f"✅ Ingestion complete: {category_key} | "
        f"{len(all_chunks)} chunks | "
        f"Collection: {collection_name}"
    )
    return True


def ingest_all():
    """Ingest all law categories that have PDFs."""
    logger.info("Starting full ingestion pipeline...")
    results = {}

    for category_key in LAW_COLLECTIONS:
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing: {category_key}")
        logger.info(f"{'='*50}")
        success = ingest_law_category(category_key)
        results[category_key] = success

    logger.info("\n=== INGESTION SUMMARY ===")
    for cat, success in results.items():
        status = "✅" if success else "⚠️  (no PDFs found)"
        logger.info(f"  {status} {cat}")

    return results


# ── Run Ingestion ─────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Nepal Law AI Ingestion")
    parser.add_argument(
        "--category",
        type=str,
        default="all",
        help="Category to ingest (constitution/traffic/cyber/criminal/all)",
    )
    args = parser.parse_args()

    # Create log dir
    (ROOT_DIR / "logs").mkdir(exist_ok=True)

    if args.category == "all":
        ingest_all()
    else:
        ingest_law_category(args.category)
