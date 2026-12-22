"""
Mock Speech-to-Text Provider for Development & Offline Testing.
Clearly labeled as development fallback (does not fake production latency).
"""
import time
import os
from typing import Optional
from stt.base import SpeechToTextProvider, STTResult


class MockSTTProvider(SpeechToTextProvider):
    """
    Mock STT Provider used when SARVAM_API_KEY is not set or during testing.
    Can return hardcoded text or simulate audio processing.
    """

    def __init__(self, default_text: str = "What is MSMARCO dataset used for in machine learning?"):
        self.default_text = default_text

    async def transcribe_audio_bytes(
        self, audio_bytes: bytes, filename: str = "audio.wav", language_code: Optional[str] = None
    ) -> STTResult:
        t0 = time.perf_counter()
        
        # Simple heuristic fallback if filename contains query clues
        text = self.default_text
        latency = (time.perf_counter() - t0) * 1000.0

        return STTResult(
            text=text,
            language=language_code or "en",
            confidence=0.99,
            latency_ms=round(latency, 2),
            provider="MockSTT (Development Fallback)",
            metadata={"simulated": True, "bytes_length": len(audio_bytes)}
        )

    async def transcribe_file(
        self, file_path: str, language_code: Optional[str] = None
    ) -> STTResult:
        if not os.path.exists(file_path):
            # If simulated test path, return mock directly
            return await self.transcribe_audio_bytes(b"mock_audio", filename=file_path, language_code=language_code)

        with open(file_path, "rb") as f:
            content = f.read()
        return await self.transcribe_audio_bytes(content, filename=os.path.basename(file_path), language_code=language_code)
