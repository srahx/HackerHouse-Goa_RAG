"""
Unit Tests for Retrieval, VectorStore, and BM25.
"""
import pytest
import numpy as np
from retrieval.vector_store import NumpyVectorStore
from retrieval.bm25_store import BM25Store
from retrieval.hybrid import HybridRetriever


def test_numpy_vector_store():
    store = NumpyVectorStore(dimension=4)
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0]
    ], dtype=np.float32)
    meta = [{"chunk_id": "c1"}, {"chunk_id": "c2"}, {"chunk_id": "c3"}]

    store.add_vectors(vectors, meta)

    query = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0][1]["chunk_id"] == "c1"
    assert results[0][0] > results[1][0]


def test_bm25_store():
    store = BM25Store()
    chunks = [
        {"chunk_id": "c1", "text": "Retrieval Augmented Generation with LLMs"},
        {"chunk_id": "c2", "text": "Speech to Text with Sarvam AI Saarika"},
        {"chunk_id": "c3", "text": "Deep learning models in PyTorch"}
    ]
    store.build_index(chunks)

    results = store.search("Sarvam Speech", top_k=2)
    assert len(results) >= 1
    assert results[0][1]["chunk_id"] == "c2"


def test_reciprocal_rank_fusion():
    retriever = HybridRetriever(vector_store=None, bm25_store=None)

    dense_res = [
        (0.95, {"chunk_id": "c1", "text": "Text 1"}),
        (0.80, {"chunk_id": "c2", "text": "Text 2"})
    ]
    bm25_res = [
        (10.5, {"chunk_id": "c2", "text": "Text 2"}),
        (8.2, {"chunk_id": "c3", "text": "Text 3"})
    ]

    fused = retriever.reciprocal_rank_fusion(dense_res, bm25_res, top_k=3)
    assert len(fused) == 3
    # c2 is present in both lists, so it should rank first or high
    assert "fused_score" in fused[0]
