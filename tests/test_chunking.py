"""
Unit Tests for Advanced Chunking Engine.
"""
import pytest
from ingestion.chunking import ChunkingEngine, DocumentChunk


def test_semantic_chunking():
    engine = ChunkingEngine()
    text = "Machine learning is a field of artificial intelligence. It uses statistical models to learn from data. Deep learning expands on this with neural networks."
    chunks = engine.semantic_chunking(text, doc_id="doc_1", max_chunk_words=15)
    
    assert len(chunks) >= 1
    assert isinstance(chunks[0], DocumentChunk)
    assert chunks[0].metadata["strategy"] == "semantic"
    assert chunks[0].document_id == "doc_1"


def test_sentence_window_chunking():
    engine = ChunkingEngine()
    text = "Sentence one. Sentence two is core. Sentence three is context."
    chunks = engine.sentence_window_chunking(text, doc_id="doc_2", window_size=1)

    assert len(chunks) == 3
    assert chunks[1].metadata["strategy"] == "sentence_window"
    assert "Sentence one" in chunks[1].text
    assert "Sentence three" in chunks[1].text


def test_adaptive_size_chunking():
    engine = ChunkingEngine()
    text = "Short header paragraph.\n\nLonger second paragraph detailing how RAG architectures function using hybrid search algorithms and rerankers for accuracy."
    chunks = engine.adaptive_size_chunking(text, doc_id="doc_3")

    assert len(chunks) >= 2
    strategies = [c.metadata["strategy"] for c in chunks]
    assert "adaptive" in strategies


def test_process_document_metadata():
    engine = ChunkingEngine()
    doc = {
        "document_id": "msmarco_99",
        "title": "MSMARCO Title",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Valid test passage text content."
    }
    chunks = engine.process_document(doc, strategy="semantic")
    
    assert len(chunks) >= 1
    meta = chunks[0].metadata
    assert meta["title"] == "MSMARCO Title"
    assert meta["source"] == "MSMARCO-XI"
    assert meta["language"] == "en"
