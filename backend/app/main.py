"""
FastAPI Main Application Entry Point.
Initializes data indexes, sets up RAG Orchestrator, mounts API routes and static frontend.
"""
import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.api.endpoints import router as api_router, set_orchestrator

from ingestion.download import download_msmarco_xi, SAMPLE_DOCUMENTS
from ingestion.indexer import DatasetIndexer
from retrieval.vector_store import NumpyVectorStore, FAISSVectorStore
from retrieval.bm25_store import BM25Store
from retrieval.hybrid import HybridRetriever

from stt.sarvam import SarvamSTTProvider
from stt.mock import MockSTTProvider
from generation.generator import LLMGenerator
from orchestrator.pipeline import RAGOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("rag_app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup & shutdown handler."""
    logger.info("Initializing Voice-Enabled RAG System...")

    # Load or build dataset & indexes
    indexer = DatasetIndexer(
        model_name=settings.EMBEDDING_MODEL,
        vector_db_path=settings.VECTOR_DB_PATH,
        bm25_index_path=settings.BM25_INDEX_PATH
    )

    vec_store = NumpyVectorStore()
    bm25_store = BM25Store()

    if not vec_store.load(settings.VECTOR_DB_PATH) or not bm25_store.load(settings.BM25_INDEX_PATH):
        logger.info("Indexes not found locally. Building indexes from MSMARCO dataset...")
        docs = download_msmarco_xi(settings.DATASET_PATH, num_samples=100)
        vec_store, bm25_store, _ = indexer.build_indexes(docs, strategy="semantic")

    # Initialize Retriever
    retriever = HybridRetriever(
        vector_store=vec_store,
        bm25_store=bm25_store,
        embedder_model_name=settings.EMBEDDING_MODEL,
        rrf_k=settings.RRF_K
    )

    # Initialize STT Provider (Sarvam or Mock Fallback)
    if settings.SARVAM_API_KEY:
        logger.info("Using SarvamSTTProvider for Speech-to-Text.")
        stt_provider = SarvamSTTProvider(api_key=settings.SARVAM_API_KEY)
    else:
        logger.info("SARVAM_API_KEY missing. Using MockSTTProvider development fallback.")
        stt_provider = MockSTTProvider()

    # Initialize LLM Generator
    generator = LLMGenerator(
        provider=settings.LLM_PROVIDER,
        api_key=settings.LLM_API_KEY,
        model=settings.LLM_MODEL
    )

    # Initialize Orchestrator
    orchestrator = RAGOrchestrator(
        stt_provider=stt_provider,
        retriever=retriever,
        generator=generator
    )

    set_orchestrator(orchestrator)
    logger.info("RAG Pipeline Orchestrator successfully loaded and ready for queries!")

    yield

    logger.info("Shutting down Voice-Enabled RAG System.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan
)

# Enable CORS for frontend interactions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API endpoints
app.include_router(api_router)

# Mount frontend directory for web interface
frontend_dir = os.path.abspath("frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
