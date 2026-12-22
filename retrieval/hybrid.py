"""
Hybrid Search Retriever incorporating Parallel Dense Vector Search, BM25 Search,
Reciprocal Rank Fusion (RRF), and Cross-Encoder Reranking.
"""
import time
import asyncio
import logging
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer

from retrieval.vector_store import VectorStore, NumpyVectorStore, FAISSVectorStore
from retrieval.bm25_store import BM25Store
from retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Parallel Hybrid Search Engine (Dense Vector + BM25 Lexical + RRF + Reranker).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        embedder_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        rrf_k: int = 60
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k
        self.embedder_model_name = embedder_model_name
        self.embedder: SentenceTransformer = None
        self.reranker = Reranker(model_name=embedder_model_name)

    def _get_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            self.embedder = SentenceTransformer(self.embedder_model_name)
        return self.embedder

    def dense_search(self, query: str, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        embedder = self._get_embedder()
        
        # In-memory query embedding cache for extreme latency optimization
        if not hasattr(self, "_query_cache"):
            self._query_cache = {}
        
        if query in self._query_cache:
            query_vec = self._query_cache[query]
        else:
            query_vec = embedder.encode(query, normalize_embeddings=True)
            if len(self._query_cache) > 1000:
                self._query_cache.clear()
            self._query_cache[query] = query_vec

        return self.vector_store.search(query_vec, top_k=top_k)

    def bm25_search(self, query: str, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        return self.bm25_store.search(query, top_k=top_k)

    def reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[float, Dict[str, Any]]],
        bm25_results: List[Tuple[float, Dict[str, Any]]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Calculates Reciprocal Rank Fusion score:
        RRF_score(d) = sum(1 / (k + rank_i(d)))
        """
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}
        dense_score_map: Dict[str, float] = {}
        bm25_score_map: Dict[str, float] = {}

        # Process Dense Ranks
        for rank, (score, chunk) in enumerate(dense_results):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            chunk_map[cid] = chunk
            dense_score_map[cid] = score

        # Process BM25 Ranks
        for rank, (score, chunk) in enumerate(bm25_results):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank + 1))
            chunk_map[cid] = chunk
            bm25_score_map[cid] = score

        # Sort by fused RRF score
        sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

        fused_chunks = []
        for cid in sorted_ids:
            chunk_data = dict(chunk_map[cid])
            chunk_data["dense_score"] = dense_score_map.get(cid, 0.0)
            chunk_data["bm25_score"] = bm25_score_map.get(cid, 0.0)
            chunk_data["fused_score"] = round(scores[cid], 5)
            fused_chunks.append(chunk_data)

        return fused_chunks

    async def search_async(
        self,
        query: str,
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        top_k_fused: int = 10,
        top_k_final: int = 5
    ) -> Dict[str, Any]:
        """
        Asynchronously runs Dense & BM25 retrieval in parallel, fuses results with RRF,
        and reranks candidates. Returns detailed latency metrics per sub-stage.
        """
        t0 = time.perf_counter()

        loop = asyncio.get_event_loop()

        t_dense_start = time.perf_counter()
        dense_task = loop.run_in_executor(None, self.dense_search, query, top_k_dense)
        bm25_task = loop.run_in_executor(None, self.bm25_search, query, top_k_bm25)

        dense_results, bm25_results = await asyncio.gather(dense_task, bm25_task)
        t_retrieval_end = time.perf_counter()

        # Reciprocal Rank Fusion
        t_rrf_start = time.perf_counter()
        fused_candidates = self.reciprocal_rank_fusion(dense_results, bm25_results, top_k=top_k_fused)
        t_rrf_end = time.perf_counter()

        # Reranking
        t_rerank_start = time.perf_counter()
        final_context = self.reranker.rerank(query, fused_candidates, top_k=top_k_final)
        t_rerank_end = time.perf_counter()

        total_latency = (time.perf_counter() - t0) * 1000.0

        return {
            "query": query,
            "results": final_context,
            "num_retrieved": len(final_context),
            "latencies_ms": {
                "parallel_retrieval_ms": round((t_retrieval_end - t_dense_start) * 1000.0, 2),
                "rrf_fusion_ms": round((t_rrf_end - t_rrf_start) * 1000.0, 2),
                "reranking_ms": round((t_rerank_end - t_rerank_start) * 1000.0, 2),
                "total_hybrid_ms": round(total_latency, 2)
            }
        }
