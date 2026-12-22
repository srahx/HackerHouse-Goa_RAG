"""
Lightweight Query Router.
Analyzes user queries for domain scope, language detection, intent type,
and immediate refusal triggers without invoking slow LLM calls.
"""
import re
import logging
from typing import Dict, Any, List
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class QueryRouteResult(BaseModel):
    original_query: str
    normalized_query: str
    is_in_scope: bool
    language: str
    query_type: str
    requires_retrieval: bool
    refuse_immediately: bool
    refusal_reason: str = ""


# Keywords associated with MSMARCO knowledge domain & tech topics
DOMAIN_KEYWORDS = [
    "msmarco", "rag", "retrieval", "generation", "vector", "embedding", "rrf",
    "bm25", "ai4bharat", "language", "nlp", "sarvam", "speech", "stt", "guardrail",
    "hacker house", "goa", "dataset", "learning", "model", "algorithm", "passage",
    "search", "machine learning", "deep learning", "ai", "indic", "hindi", "bengali",
    "tamil", "telugu", "marathi"
]

OUT_OF_SCOPE_KEYWORDS = [
    "football", "cricket score", "movie actor", "recipe for cake", "buy bitcoin",
    "who won the world cup", "best restaurant in paris", "weather in tokio"
]

INDIC_LANG_PATTERNS = {
    "hi": r'[\u0900-\u097F]',
    "bn": r'[\u0980-\u09FF]',
    "ta": r'[\u0B80-\u0BFF]',
    "te": r'[\u0C00-\u0C7F]',
    "mr": r'[\u0900-\u097F]'  # Devanagari script shared with Hindi
}


class QueryRouter:
    """
    Ultra-fast rule-and-heuristic-based query router.
    Executes in < 1 ms.
    """

    @staticmethod
    def detect_language(text: str) -> str:
        """Detect language using Unicode script range matching."""
        for lang, pattern in INDIC_LANG_PATTERNS.items():
            if re.search(pattern, text):
                return lang
        return "en"

    @staticmethod
    def normalize_query(text: str) -> str:
        """Clean and normalize query string."""
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)
        return text

    def route_query(self, query: str) -> QueryRouteResult:
        normalized = self.normalize_query(query)
        q_lower = normalized.lower()
        lang = self.detect_language(normalized)

        # 1. Check for obvious out of scope topics
        for oos in OUT_OF_SCOPE_KEYWORDS:
            if oos in q_lower:
                return QueryRouteResult(
                    original_query=query,
                    normalized_query=normalized,
                    is_in_scope=False,
                    language=lang,
                    query_type="out_of_scope",
                    requires_retrieval=False,
                    refuse_immediately=True,
                    refusal_reason=f"Topic '{oos}' is outside the MSMARCO knowledge base."
                )

        # 2. Check for domain keyword relevance
        has_domain_keyword = any(kw in q_lower for kw in DOMAIN_KEYWORDS)
        
        # Generic factual / research queries defaults to in-scope
        is_in_scope = has_domain_keyword or len(normalized.split()) >= 3

        query_type = "factual"
        if "?" in normalized or q_lower.startswith(("what", "how", "why", "where", "who", "which", "kya", "kaise")):
            query_type = "factual"
        elif q_lower.startswith(("explain", "describe", "summarize")):
            query_type = "procedural"

        return QueryRouteResult(
            original_query=query,
            normalized_query=normalized,
            is_in_scope=is_in_scope,
            language=lang,
            query_type=query_type,
            requires_retrieval=True,
            refuse_immediately=not is_in_scope,
            refusal_reason="" if is_in_scope else "Query is completely unrelated to dataset context."
        )
