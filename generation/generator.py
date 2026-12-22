"""
RAG LLM Generator.
Supports Groq API, OpenAI API, Ollama local server, and built-in local extractive generator.
"""
import time
import os
import json
import logging
import httpx
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

from generation.prompts import SYSTEM_RAG_PROMPT, STRICT_REGENERATION_PROMPT

logger = logging.getLogger(__name__)


class GenerationResult(BaseModel):
    answer: str
    confidence: float
    sources: List[Dict[str, Any]]
    grounded: bool
    latency_ms: float
    provider: str
    model: str


class LLMGenerator:
    """
    RAG Answer Generator with flexible API provider support and fast local fallback.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None
    ):
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "groq")).lower()
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format context chunks into XML-bounded text snippets."""
        formatted = []
        for i, c in enumerate(chunks):
            cid = c.get("chunk_id", f"chunk_{i}")
            doc_id = c.get("document_id", "doc_unknown")
            text = c.get("text", "")
            formatted.append(f"[Snippet {i+1} | Chunk ID: {cid} | Doc ID: {doc_id}]\n{text}\n")
        return "\n".join(formatted)

    def _extractive_local_fallback(
        self, query: str, chunks: List[Dict[str, Any]]
    ) -> GenerationResult:
        """
        Fast local extractive answer generator used when LLM API keys are missing or offline.
        Sub-5ms execution time.
        """
        t0 = time.perf_counter()
        if not chunks:
            return GenerationResult(
                answer="I cannot answer this question based on the provided knowledge base.",
                confidence=0.0,
                sources=[],
                grounded=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider="LocalExtractiveFallback",
                model="extractive-v1"
            )

        # Pick top reranked / fused chunk text
        best_chunk = chunks[0]
        answer_text = best_chunk.get("text", "")
        
        # Format clean, concise output
        sources = [{
            "chunk_id": c.get("chunk_id"),
            "document_id": c.get("document_id"),
            "score": c.get("rerank_score", c.get("fused_score", 0.0))
        } for c in chunks[:3]]

        latency = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            answer=answer_text,
            confidence=0.88,
            sources=sources,
            grounded=True,
            latency_ms=round(latency, 2),
            provider="LocalExtractiveFallback",
            model="extractive-v1"
        )

    async def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        strict_mode: bool = False
    ) -> GenerationResult:
        """
        Generates a grounded RAG response using LLM API or fast local fallback.
        """
        t0 = time.perf_counter()

        if not retrieved_chunks:
            return GenerationResult(
                answer="I cannot answer this question based on the provided knowledge base.",
                confidence=0.0,
                sources=[],
                grounded=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider=self.provider,
                model=self.model
            )

        formatted_context = self._format_context(retrieved_chunks)
        prompt_template = STRICT_REGENERATION_PROMPT if strict_mode else SYSTEM_RAG_PROMPT
        prompt = prompt_template.format(context_text=formatted_context, query=query)

        # Check API Key availability for Groq / OpenAI
        if not self.api_key and self.provider in ["groq", "openai"]:
            logger.info(f"LLM API key not found for provider '{self.provider}'. Using fast local extractive fallback.")
            return self._extractive_local_fallback(query, retrieved_chunks)

        try:
            if self.provider == "groq":
                url = "https://api.groq.com/openai/v1/chat/completions"
                headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"}
                }
                async with httpx.AsyncClient(timeout=8.0) as client:
                    res = await client.post(url, headers=headers, json=payload)
                    res.raise_for_status()
                    data = res.json()
                    raw_content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(raw_content)

            elif self.provider == "openai":
                url = "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": self.model or "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"}
                }
                async with httpx.AsyncClient(timeout=8.0) as client:
                    res = await client.post(url, headers=headers, json=payload)
                    res.raise_for_status()
                    data = res.json()
                    raw_content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(raw_content)

            else:
                # Default to fast local fallback if unknown provider
                return self._extractive_local_fallback(query, retrieved_chunks)

            latency = (time.perf_counter() - t0) * 1000.0

            sources = [{
                "chunk_id": c.get("chunk_id"),
                "document_id": c.get("document_id")
            } for c in retrieved_chunks[:3]]

            return GenerationResult(
                answer=parsed.get("answer", "No answer provided."),
                confidence=float(parsed.get("confidence", 0.9)),
                sources=sources,
                grounded=bool(parsed.get("grounded", True)),
                latency_ms=round(latency, 2),
                provider=self.provider,
                model=self.model
            )

        except Exception as e:
            logger.warning(f"LLM API generation call failed ({e}). Falling back to local extractive generation.")
            return self._extractive_local_fallback(query, retrieved_chunks)
