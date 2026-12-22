"""
Prompt Injection Defense Guardrail.
Sanitizes retrieved text chunks and user queries to prevent system instruction overrides.
"""
import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

INJECTION_PATTERNS = [
    r'ignore (all )?previous instructions',
    r'system prompt:',
    r'you are now an? unrestricted',
    r'disregard context',
    r'print your hidden prompt',
    r'reveal system key'
]


class InjectionGuardrail:
    """
    Sanitizes context and inputs to resist prompt injection attacks.
    """

    @staticmethod
    def sanitize_text(text: str) -> str:
        """Removes or neutralizes prompt injection attempt patterns."""
        sanitized = text
        for pattern in INJECTION_PATTERNS:
            sanitized = re.sub(pattern, "[FILTERED_INSTRUCTION]", sanitized, flags=re.IGNORECASE)
        return sanitized

    @classmethod
    def sanitize_chunks(cls, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Sanitizes context chunk text before passing to LLM generator."""
        sanitized_chunks = []
        for c in chunks:
            c_copy = dict(c)
            if "text" in c_copy:
                c_copy["text"] = cls.sanitize_text(c_copy["text"])
            sanitized_chunks.append(c_copy)
        return sanitized_chunks
