"""
Sarvam AI Speech-to-Text Provider Implementation.
"""
import time
import os
import logging
import httpx
from typing import Optional
from stt.base import SpeechToTextProvider, STTResult

logger = logging.getLogger(__name__)

SARVAM_STT_ENDPOINT = "https://api.sarvam.ai/speech-to-text"


class SarvamSTTProvider(SpeechToTextProvider):
    """
    Speech-to-Text integration using Sarvam AI API.
    Uses SARVAM_API_KEY environment variable.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY", "")
        if not self.api_key:
            logger.warning("SARVAM_API_KEY not set. SarvamSTTProvider will fail if invoked.")

    async def transcribe_audio_bytes(
        self, audio_bytes: bytes, filename: str = "audio.wav", language_code: Optional[str] = "hi-IN"
    ) -> STTResult:
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY environment variable is missing. Cannot call Sarvam STT API.")

        t0 = time.perf_counter()
        headers = {
            "api-subscription-key": self.api_key
        }

        # Form data for Sarvam STT API
        files = {
            "file": (filename, audio_bytes, "audio/wav")
        }
        data = {
            "model": "saarika:v1",
            "language_code": language_code or "hi-IN",
            "with_timestamps": "false"
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                SARVAM_STT_ENDPOINT,
                headers=headers,
                files=files,
                data=data
            )
            response.raise_for_status()
            res_json = response.json()

        latency = (time.perf_counter() - t0) * 1000.0

        text = res_json.get("transcript", "").strip()
        detected_lang = res_json.get("language_code", language_code or "hi-IN")
        confidence = float(res_json.get("confidence", 0.95))

        return STTResult(
            text=text,
            language=detected_lang,
            confidence=confidence,
            latency_ms=round(latency, 2),
            provider="SarvamAI",
            metadata=res_json
        )

    async def transcribe_file(
        self, file_path: str, language_code: Optional[str] = "hi-IN"
    ) -> STTResult:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        with open(file_path, "rb") as f:
            audio_bytes = f.read()

        filename = os.path.basename(file_path)
        return await self.transcribe_audio_bytes(audio_bytes, filename=filename, language_code=language_code)
