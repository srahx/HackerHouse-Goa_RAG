"""
FastAPI Route Endpoints.
"""
import time
from typing import Optional
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from backend.app.api.models import TextQueryRequest, APIResponse
from backend.app.config import settings

router = APIRouter()

# Global orchestrator reference initialized on startup
orchestrator_instance = None


def set_orchestrator(orchestrator):
    global orchestrator_instance
    orchestrator_instance = orchestrator


@router.post("/api/query", response_model=APIResponse)
async def process_query(
    text: Optional[str] = Form(None),
    language: Optional[str] = Form("en"),
    file: Optional[UploadFile] = File(None)
):
    """
    Primary RAG Query Endpoint.
    Accepts text or audio recording uploads.
    """
    if orchestrator_instance is None:
        raise HTTPException(status_code=503, detail="RAG Pipeline orchestrator is initializing.")

    audio_bytes = None
    filename = "audio.wav"
    if file:
        audio_bytes = await file.read()
        filename = file.filename or "recording.wav"

    if not text and not audio_bytes:
        raise HTTPException(status_code=400, detail="Must provide either text query or audio file.")

    res = await orchestrator_instance.run_pipeline(
        text_query=text,
        audio_bytes=audio_bytes,
        audio_filename=filename,
        language_code=language
    )

    transcription_text = res.transcription.text if res.transcription else None

    return APIResponse(
        query=res.query,
        transcription=transcription_text,
        answer=res.answer,
        sources=res.sources,
        grounded=res.grounded,
        confidence=res.confidence,
        latency=res.latency.model_dump(),
        status=res.status,
        status_message=res.status_message
    )


@router.get("/health")
async def health_check():
    """System health & model state verification."""
    is_ready = orchestrator_instance is not None
    return {
        "status": "healthy" if is_ready else "initializing",
        "timestamp": time.time(),
        "components": {
            "orchestrator": is_ready,
            "vector_store": is_ready,
            "bm25_store": is_ready,
            "stt_provider": "Sarvam" if settings.SARVAM_API_KEY else "Mock (Dev Fallback)"
        }
    }


@router.get("/metrics")
async def metrics():
    """Performance and telemetry metrics."""
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "llm_provider": settings.LLM_PROVIDER,
        "embedding_model": settings.EMBEDDING_MODEL,
        "status": "active"
    }


@router.get("/api/config")
async def get_config():
    """Returns safe active pipeline configuration parameters."""
    return {
        "project_name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "top_k_dense": settings.TOP_K_DENSE,
        "top_k_bm25": settings.TOP_K_BM25,
        "rrf_k": settings.RRF_K,
        "max_context_chunks": settings.MAX_CONTEXT_CHUNKS,
        "stt_configured": bool(settings.SARVAM_API_KEY)
    }
