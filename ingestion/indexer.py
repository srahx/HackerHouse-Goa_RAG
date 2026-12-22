"""
Dataset Ingestion & Indexer Pipeline.
Indexes datasets using Advanced Chunking, SentenceTransformer Embeddings, VectorStore, and BM25Store.
"""
import os
import json
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer

from ingestion.chunking import ChunkingEngine, DocumentChunk
from retrieval.vector_store import NumpyVectorStore, FAISSVectorStore, VectorStore
from retrieval.bm25_store import BM25Store

logger = logging.getLogger(__name__)


class DatasetIndexer:
    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        vector_db_path: str = "data/indexes/vector_index",
        bm25_index_path: str = "data/indexes/bm25_index.pkl"
    ):
        self.model_name = model_name
        self.vector_db_path = vector_db_path
        self.bm25_index_path = bm25_index_path
        self.embedder: Optional[SentenceTransformer] = None
        self.chunker = ChunkingEngine()

    def _get_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.embedder = SentenceTransformer(self.model_name)
        return self.embedder

    def build_indexes(
        self,
        documents: List[Dict[str, Any]],
        strategy: str = "semantic",
        batch_size: int = 64
    ) -> Tuple[VectorStore, BM25Store, List[Dict[str, Any]]]:
        """
        Process documents into chunks, generate embeddings, and build vector + BM25 indexes.
        """
        logger.info(f"Starting index build with {len(documents)} documents using strategy '{strategy}'.")
        
        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            chunks = self.chunker.process_document(doc, strategy=strategy)
            all_chunks.extend(chunks)

        logger.info(f"Generated {len(all_chunks)} chunks from {len(documents)} documents.")

        # Extract texts for embedding & indexing
        chunk_dicts = []
        texts = []
        for chunk in all_chunks:
            c_dict = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "metadata": chunk.metadata
            }
            chunk_dicts.append(c_dict)
            texts.append(chunk.text)

        # Generate Embeddings
        embedder = self._get_embedder()
        logger.info(f"Encoding {len(texts)} chunk texts...")
        embeddings = embedder.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build Vector Store
        try:
            vector_store = FAISSVectorStore(dimension=embeddings.shape[1])
            vector_store.add_vectors(embeddings, chunk_dicts)
        except Exception:
            logger.info("Falling back to NumpyVectorStore for vector storage.")
            vector_store = NumpyVectorStore(dimension=embeddings.shape[1])
            vector_store.add_vectors(embeddings, chunk_dicts)

        vector_store.save(self.vector_db_path)

        # Build BM25 Store
        bm25_store = BM25Store()
        bm25_store.build_index(chunk_dicts)
        bm25_store.save(self.bm25_index_path)

        logger.info(f"Index creation completed successfully. Indexes saved to {self.vector_db_path} and {self.bm25_index_path}")
        return vector_store, bm25_store, chunk_dicts
