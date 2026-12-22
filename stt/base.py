"""
Abstract Base Class for Speech-to-Text Providers.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pydantic import BaseModel


class STTResult(BaseModel):
    text: str
    language: str = "en"
    confidence: float = 1.0
    latency_ms: float = 0.0
    provider: str = "unknown"
    metadata: Dict[str, Any] = {}


class SpeechToTextProvider(ABC):
    """Abstract interface for Speech-To-Text services."""

    @abstractmethod
    async def transcribe_audio_bytes(
        self, audio_bytes: bytes, filename: str = "audio.wav", language_code: Optional[str] = None
    ) -> STTResult:
        """Transcribe raw audio bytes into structured STT result."""
        pass

    @abstractmethod
    async def transcribe_file(
        self, file_path: str, language_code: Optional[str] = None
    ) -> STTResult:
        """Transcribe an audio file at specified file path."""
        pass
