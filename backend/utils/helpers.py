# ============================================================
# backend/utils/helpers.py
# Shared utility functions
# ============================================================

import re
import sys
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent.parent))

from deep_translator import GoogleTranslator
from loguru import logger


def detect_language(text: str) -> str:
    """
    Detect if text is Nepali or English.

    Uses Unicode range detection:
    - Devanagari (Nepali): U+0900–U+097F
    """
    devanagari_chars = sum(
        1 for ch in text if '\u0900' <= ch <= '\u097F'
    )
    ratio = devanagari_chars / max(len(text), 1)

    if ratio > 0.2:
        return "nepali"
    return "english"


def translate_to_english(text: str) -> str:
    """Translate Nepali text to English for retrieval."""
    try:
        translator = GoogleTranslator(source="ne", target="en")
        translated = translator.translate(text)
        logger.info(f"Translated: '{text}' → '{translated}'")
        return translated
    except Exception as e:
        logger.warning(f"Translation failed: {e}")
        return text  # Return original if translation fails


def translate_to_nepali(text: str) -> str:
    """Translate English text to Nepali."""
    try:
        translator = GoogleTranslator(source="en", target="ne")
        return translator.translate(text)
    except Exception as e:
        logger.warning(f"Translation failed: {e}")
        return text


def format_citation(
    article: str,
    source: str,
    page: int,
    chapter: str = None,
) -> str:
    """
    Format a legal citation in standard format.

    Example: "Article 17, Chapter 2 — Constitution of Nepal (Page 23)"
    """
    parts = []
    if article and article != "N/A":
        parts.append(article)
    if chapter and chapter != "Unknown" and chapter != "N/A":
        parts.append(chapter)

    citation = ", ".join(parts)
    if source:
        citation += f" — {source}"
    if page:
        citation += f" (Page {page})"

    return citation


def format_grounding_badge(score: float) -> str:
    """Return an emoji badge for the grounding score."""
    if score >= 0.8:
        return "🟢 High Confidence"
    elif score >= 0.5:
        return "🟡 Moderate Confidence"
    elif score >= 0.3:
        return "🟠 Low Confidence"
    else:
        return "🔴 Very Low Confidence"


def truncate_text(text: str, max_words: int = 60) -> str:
    """Truncate text to max_words words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "..."


def clean_llm_json(text: str) -> Optional[Dict]:
    """Extract and parse JSON from LLM response."""
    # Remove markdown code fences
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)

    # Find JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return eval(match.group())  # Use eval for robustness
        except Exception:
            pass
    return None


def format_timestamp(dt: datetime = None) -> str:
    """Format datetime as readable string."""
    dt = dt or datetime.now()
    return dt.strftime("%H:%M:%S")


def get_law_category_from_question(question: str) -> str:
    """
    Auto-detect law category from question content.

    Keyword-based routing:
    - Traffic-related → "traffic"
    - Cyber-related → "cyber"
    - Crime-related → "criminal"
    - Default → "constitution"
    """
    q = question.lower()

    traffic_keywords = [
        "traffic", "vehicle", "driving", "license", "car", "motorcycle",
        "road", "speed", "fine", "police stop", "keys confiscate",
    ]
    cyber_keywords = [
        "cyber", "internet", "online", "digital", "hack", "data",
        "computer", "email", "social media", "privacy online",
    ]
    criminal_keywords = [
        "crime", "criminal", "arrest", "jail", "prison", "punishment",
        "sentence", "murder", "theft", "robbery", "assault",
    ]

    if any(kw in q for kw in traffic_keywords):
        return "traffic"
    elif any(kw in q for kw in cyber_keywords):
        return "cyber"
    elif any(kw in q for kw in criminal_keywords):
        return "criminal"
    else:
        return "constitution"
