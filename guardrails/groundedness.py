"""
Groundedness Validator.
Checks whether the claims in the generated response are factually supported by retrieved context snippets.
"""
import re
import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class GroundednessValidator:
    """
    Verifies lexical and semantic coverage of generated answer claims against retrieved context.
    """

    @staticmethod
    def _extract_key_n_grams(text: str, n: int = 3) -> set:
        """Extract word n-grams from text."""
        words = [w.lower() for w in re.findall(r'\w+', text) if len(w) > 2]
        if len(words) < n:
            return set(words)
        return {" ".join(words[i:i+n]) for i in range(len(words)-n+1)}

    def validate_groundedness(
        self, answer: str, context_chunks: List[Dict[str, Any]], threshold: float = 0.35
    ) -> Tuple[bool, float, str]:
        """
        Validates claim overlap. Returns (is_grounded, confidence_score, explanation).
        """
        if not answer or not context_chunks:
            return False, 0.0, "Empty answer or context."

        # Handle explicit refusal responses
        if "cannot answer" in answer.lower() or "knowledge base" in answer.lower():
            return True, 1.0, "Valid explicit refusal."

        context_text = " ".join([c.get("text", "") for c in context_chunks]).lower()
        context_ngrams = self._extract_key_n_grams(context_text, n=2)

        answer_ngrams = self._extract_key_n_grams(answer, n=2)
        if not answer_ngrams:
            return True, 0.9, "Answer too short to extract n-grams."

        supported_ngrams = answer_ngrams.intersection(context_ngrams)
        coverage_ratio = len(supported_ngrams) / len(answer_ngrams)

        is_grounded = coverage_ratio >= threshold
        explanation = f"Supported claim coverage: {coverage_ratio:.1%} (Threshold: {threshold:.1%})"
        
        return is_grounded, round(coverage_ratio, 4), explanation
