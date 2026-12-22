"""
Integration Test for End-to-End RAG Pipeline Orchestration.
"""
import pytest
import asyncio
from ingestion.download import download_msmarco_xi
from ingestion.indexer import DatasetIndexer
from retrieval.vector_store import NumpyVectorStore
from retrieval.bm25_store import BM25Store
from retrieval.hybrid import HybridRetriever
from stt.mock import MockSTTProvider
from generation.generator import LLMGenerator
from orchestrator.pipeline import RAGOrchestrator


@pytest.mark.asyncio
async def test_full_rag_pipeline():
    docs = download_msmarco_xi("data/raw/test_docs.json", num_samples=10)
    indexer = DatasetIndexer(vector_db_path="data/indexes/test_vec", bm25_index_path="data/indexes/test_bm25.pkl")
    vec_store, bm25_store, _ = indexer.build_indexes(docs)

    retriever = HybridRetriever(vector_store=vec_store, bm25_store=bm25_store)
    stt_provider = MockSTTProvider()
    generator = LLMGenerator(provider="local")

    orchestrator = RAGOrchestrator(
        stt_provider=stt_provider,
        retriever=retriever,
        generator=generator
    )

    # Valid factual query
    res = await orchestrator.run_pipeline(text_query="What is Retrieval-Augmented Generation?")
    assert res.status in ["SUCCESS", "INSUFFICIENT_CONTEXT"]
    assert res.latency.total_ms > 0
    assert isinstance(res.answer, str)

    # Out of scope query
    res_oos = await orchestrator.run_pipeline(text_query="What is the best football team?")
    assert res_oos.status == "OUT_OF_SCOPE"
