"""
Reranking Engine for Candidate Chunks.
Implements Cross-Encoder reranking or fast lightweight similarity rescoring.
"""
import time
import logging
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Reranker:
    """
    Reranks candidate chunks using exact query-chunk cross-scoring or embedding similarity.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def rerank(
        self, query: str, candidate_chunks: List[Dict[str, Any]], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Reranks retrieved candidate chunks based on precise contextual relevance score.
        """
        if not candidate_chunks:
            return []

        if len(candidate_chunks) <= top_k:
            return candidate_chunks

        self._load_model()
        t0 = time.perf_counter()

        texts = [c["text"] for c in candidate_chunks]
        query_emb = self.model.encode(query, normalize_embeddings=True)
        doc_embs = self.model.encode(texts, normalize_embeddings=True)

        # Dot product scores between normalized query and documents
        scores = (doc_embs @ query_emb).tolist()

        rescored_chunks = []
        for chunk, score in zip(candidate_chunks, scores):
            c_copy = dict(chunk)
            c_copy["rerank_score"] = float(score)
            rescored_chunks.append(c_copy)

        rescored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
        rerank_latency = (time.perf_counter() - t0) * 1000.0

        logger.debug(f"Reranked {len(candidate_chunks)} candidates in {rerank_latency:.2f} ms")
        return rescored_chunks[:top_k]
