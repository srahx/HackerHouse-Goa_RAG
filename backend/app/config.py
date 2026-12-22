"""
Global Application Configuration using Pydantic Settings.
"""
import os
from pydantic import BaseModel


class Settings(BaseModel):
    PROJECT_NAME: str = "Voice-Enabled RAG — Hacker House Goa 2026"
    VERSION: str = "1.0.0"
    
    SARVAM_API_KEY: str = os.environ.get("SARVAM_API_KEY", "")
    LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "groq")
    LLM_API_KEY: str = os.environ.get("LLM_API_KEY", "")
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
    EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    VECTOR_DB_PATH: str = os.environ.get("VECTOR_DB_PATH", "data/indexes/vector_index")
    BM25_INDEX_PATH: str = os.environ.get("BM25_INDEX_PATH", "data/indexes/bm25_index.pkl")
    DATASET_PATH: str = os.environ.get("DATASET_PATH", "data/raw/msmarco_xi.json")

    TOP_K_DENSE: int = int(os.environ.get("TOP_K_DENSE", "20"))
    TOP_K_BM25: int = int(os.environ.get("TOP_K_BM25", "20"))
    RRF_K: int = int(os.environ.get("RRF_K", "60"))
    RERANK_TOP_K: int = int(os.environ.get("RERANK_TOP_K", "10"))
    MAX_CONTEXT_CHUNKS: int = int(os.environ.get("MAX_CONTEXT_CHUNKS", "5"))

    HOST: str = os.environ.get("HOST", "0.0.0.0")
    PORT: int = int(os.environ.get("PORT", "8000"))


settings = Settings()
