"""
RAG Orchestrator Harness.
Coordinates the end-to-end Voice-Enabled RAG pipeline:
STT -> Router -> Hybrid Retrieval -> RRF -> Reranker -> Injection Guardrail -> Generator -> Groundedness Check -> Final Answer.
"""
import uuid
import logging
from typing import Dict, Any, Optional, Union, List
from pydantic import BaseModel

from stt.base import SpeechToTextProvider, STTResult
from stt.sarvam import SarvamSTTProvider
from stt.mock import MockSTTProvider

from generation.router import QueryRouter, QueryRouteResult
from retrieval.hybrid import HybridRetriever
from generation.generator import LLMGenerator, GenerationResult

from guardrails.safety import SafetyGuardrail
from guardrails.injection import InjectionGuardrail
from guardrails.context_validator import ContextValidator
from guardrails.groundedness import GroundednessValidator

from orchestrator.latency_tracker import LatencyTracker, LatencyMetrics

logger = logging.getLogger(__name__)


class PipelineResponse(BaseModel):
    request_id: str
    query: str
    transcription: Optional[STTResult] = None
    answer: str
    confidence: float
    sources: List[Dict[str, Any]]
    grounded: bool
    status: str
    status_message: str
    latency: LatencyMetrics


class RAGOrchestrator:
    """
    Production RAG Orchestration Engine.
    """

    def __init__(
        self,
        stt_provider: SpeechToTextProvider,
        retriever: HybridRetriever,
        generator: LLMGenerator
    ):
        self.stt_provider = stt_provider
        self.retriever = retriever
        self.generator = generator

        self.router = QueryRouter()
        self.safety = SafetyGuardrail()
        self.injection = InjectionGuardrail()
        self.context_validator = ContextValidator()
        self.groundedness = GroundednessValidator()

    async def run_pipeline(
        self,
        text_query: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_filename: str = "recording.wav",
        language_code: Optional[str] = None
    ) -> PipelineResponse:
        """
        Executes end-to-end RAG pipeline with full latency tracking and guardrail enforcement.
        """
        tracker = LatencyTracker()
        request_id = f"req_{uuid.uuid4().hex[:8]}"

        # 1. Speech-to-Text Stage
        stt_result: Optional[STTResult] = None
        if audio_bytes:
            tracker.start_stage("stt")
            try:
                stt_result = await self.stt_provider.transcribe_audio_bytes(
                    audio_bytes, filename=audio_filename, language_code=language_code
                )
                query = stt_result.text
            except Exception as e:
                logger.error(f"STT transcription failed: {e}")
                query = text_query or ""
            tracker.stop_stage("stt")
        else:
            query = text_query or ""

        if not query.strip():
            tracker.finalize()
            return PipelineResponse(
                request_id=request_id,
                query="",
                transcription=stt_result,
                answer="No speech or query text received.",
                confidence=0.0,
                sources=[],
                grounded=False,
                status="EMPTY_QUERY",
                status_message="Provided query or audio transcription was empty.",
                latency=tracker.finalize()
            )

        # 2. Safety Guardrail Check
        is_safe, safety_reason = self.safety.validate_query(query)
        if not is_safe:
            return PipelineResponse(
                request_id=request_id,
                query=query,
                transcription=stt_result,
                answer=f"Request refused: {safety_reason}",
                confidence=0.0,
                sources=[],
                grounded=False,
                status="UNSAFE_QUERY",
                status_message=safety_reason,
                latency=tracker.finalize()
            )

        # 3. Query Routing Stage
        tracker.start_stage("routing")
        route: QueryRouteResult = self.router.route_query(query)
        tracker.stop_stage("routing")

        if route.refuse_immediately:
            return PipelineResponse(
                request_id=request_id,
                query=query,
                transcription=stt_result,
                answer="I can't answer that from the available knowledge base.",
                confidence=0.0,
                sources=[],
                grounded=False,
                status="OUT_OF_SCOPE",
                status_message=route.refusal_reason or "Query out of domain scope.",
                latency=tracker.finalize()
            )

        # 4. Hybrid Retrieval Stage (Parallel Dense + BM25 + RRF + Rerank)
        tracker.start_stage("retrieval")
        search_res = await self.retriever.search_async(
            route.normalized_query, top_k_dense=20, top_k_bm25=20, top_k_fused=10, top_k_final=5
        )
        tracker.stop_stage("retrieval")

        raw_chunks = search_res["results"]

        # 5. Injection Guardrail & Context Validation Stage
        tracker.start_stage("guardrail")
        sanitized_chunks = self.injection.sanitize_chunks(raw_chunks)
        has_sufficient_context, filtered_chunks, context_reason = self.context_validator.validate_context(
            query, sanitized_chunks
        )
        tracker.stop_stage("guardrail")

        if not has_sufficient_context:
            return PipelineResponse(
                request_id=request_id,
                query=query,
                transcription=stt_result,
                answer="I cannot answer this question based on the provided knowledge base.",
                confidence=0.0,
                sources=[],
                grounded=False,
                status="INSUFFICIENT_CONTEXT",
                status_message=context_reason,
                latency=tracker.finalize()
            )

        # 6. Answer Generation Stage
        tracker.start_stage("generation")
        gen_result: GenerationResult = await self.generator.generate_answer(
            route.normalized_query, filtered_chunks, strict_mode=False
        )
        tracker.stop_stage("generation")

        # 7. Groundedness Validation & Regeneration Fallback
        tracker.start_stage("guardrail")
        is_grounded, coverage_score, grounded_reason = self.groundedness.validate_groundedness(
            gen_result.answer, filtered_chunks
        )

        if not is_grounded:
            logger.info("First generation failed groundedness check. Attempting strict regeneration...")
            gen_result = await self.generator.generate_answer(
                route.normalized_query, filtered_chunks, strict_mode=True
            )
            is_grounded, coverage_score, grounded_reason = self.groundedness.validate_groundedness(
                gen_result.answer, filtered_chunks
            )

        tracker.stop_stage("guardrail")

        if not is_grounded:
            return PipelineResponse(
                request_id=request_id,
                query=query,
                transcription=stt_result,
                answer="I cannot provide a verified answer supported by the knowledge base.",
                confidence=round(coverage_score, 2),
                sources=[],
                grounded=False,
                status="UNGROUNDED_ANSWER_REFUSED",
                status_message="Answer failed groundedness verification against context.",
                latency=tracker.finalize()
            )

        return PipelineResponse(
            request_id=request_id,
            query=query,
            transcription=stt_result,
            answer=gen_result.answer,
            confidence=gen_result.confidence,
            sources=gen_result.sources,
            grounded=True,
            status="SUCCESS",
            status_message="Pipeline executed successfully with grounded answer.",
            latency=tracker.finalize()
        )
