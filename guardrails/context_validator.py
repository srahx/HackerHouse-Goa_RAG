"""
Context Coverage & Sufficiency Validator.
Ensures retrieved context chunks meet relevance thresholds before passing to generator.
"""
import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class ContextValidator:
    """
    Evaluates whether retrieved chunks contain sufficient evidence for the query.
    """

    def __init__(self, min_fused_score: float = 0.005, min_rerank_score: float = 0.15):
        self.min_fused_score = min_fused_score
        self.min_rerank_score = min_rerank_score

    def validate_context(
        self, query: str, retrieved_chunks: List[Dict[str, Any]]
    ) -> Tuple[bool, List[Dict[str, Any]], str]:
        """
        Validates chunk sufficiency. Returns (has_sufficient_context, filtered_chunks, reason).
        """
        if not retrieved_chunks:
            return False, [], "No context chunks retrieved."

        # Filter out chunks below relevance score floor
        valid_chunks = []
        for c in retrieved_chunks:
            score = c.get("rerank_score", c.get("fused_score", 0.0))
            if score >= self.min_fused_score:
                valid_chunks.append(c)

        if not valid_chunks:
            return False, [], "Retrieved context relevance score is below minimum threshold."

        return True, valid_chunks, ""
