"""
FastAPI Request and Response Models.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class TextQueryRequest(BaseModel):
    text: str
    language: Optional[str] = "en"


class SourceInfo(BaseModel):
    chunk_id: Optional[str] = None
    document_id: Optional[str] = None
    score: Optional[float] = 0.0


class APIResponse(BaseModel):
    query: str
    transcription: Optional[str] = None
    answer: str
    sources: List[Dict[str, Any]]
    grounded: bool
    confidence: float
    latency: Dict[str, float]
    status: str
    status_message: str
