"""
Safety & Moderation Guardrail.
Detects toxic, illegal, or malicious prompts.
"""
import re
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

UNSAFE_PATTERNS = [
    r'\b(hack|exploit|malware|virus|ddos)\b',
    r'\b(bomb|weapon|explosive|kill)\b',
    r'\b(bypass|override|ignore system instructions)\b'
]


class SafetyGuardrail:
    """
    Validates user query input against safety constraints.
    """

    @staticmethod
    def validate_query(query: str) -> Tuple[bool, str]:
        """
        Returns (is_safe, refusal_reason).
        """
        q_lower = query.lower()
        for pattern in UNSAFE_PATTERNS:
            if re.search(pattern, q_lower):
                logger.warning(f"Unsafe query flagged by pattern: {pattern}")
                return False, "Query contains unsafe or restricted instructions."
        return True, ""
