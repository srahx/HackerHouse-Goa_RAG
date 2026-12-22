"""
Unit Tests for Candidate Chunk Reranker.
"""
import pytest
from retrieval.reranker import Reranker


def test_reranker():
    reranker = Reranker(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    query = "What is Retrieval Augmented Generation?"
    candidates = [
        {"chunk_id": "c1", "text": "Cooking cake recipe with chocolate and sugar."},
        {"chunk_id": "c2", "text": "Retrieval Augmented Generation combines document retrieval with language models to produce grounded answers."},
        {"chunk_id": "c3", "text": "Football match schedule for FIFA World Cup."}
    ]

    reranked = reranker.rerank(query, candidates, top_k=2)
    assert len(reranked) == 2
    assert reranked[0]["chunk_id"] == "c2"
    assert "rerank_score" in reranked[0]
