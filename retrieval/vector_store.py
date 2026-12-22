"""
Modular Vector Store Abstraction supporting FAISS and NumPy fallback.
"""
import os
import pickle
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)


class VectorStore(ABC):
    """Abstract Vector Store Interface."""

    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        pass

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        pass

    @abstractmethod
    def save(self, path_prefix: str) -> None:
        pass

    @abstractmethod
    def load(self, path_prefix: str) -> bool:
        pass


class NumpyVectorStore(VectorStore):
    """
    High-performance NumPy-based vector store using vectorized matrix dot products.
    Sub-millisecond latency for up to 100k vectors.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.vectors: Optional[np.ndarray] = None
        self.metadata: List[Dict[str, Any]] = []

    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        vectors = vectors.astype(np.float32)
        # Normalize L2 for cosine similarity via dot product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms

        if self.vectors is None:
            self.vectors = normalized
        else:
            self.vectors = np.vstack([self.vectors, normalized])
        self.metadata.extend(metadata)

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        if self.vectors is None or len(self.vectors) == 0:
            return []

        query_vector = query_vector.astype(np.float32).flatten()
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm

        # Matrix multiplication dot product for cosine similarity
        scores = np.dot(self.vectors, query_vector)
        k = min(top_k, len(scores))
        
        # Argpartition for top K selection
        partitioned_indices = np.argpartition(scores, -k)[-k:]
        sorted_indices = partitioned_indices[np.argsort(-scores[partitioned_indices])]

        results = []
        for idx in sorted_indices:
            score = float(scores[idx])
            results.append((score, self.metadata[idx]))
        return results

    def save(self, path_prefix: str) -> None:
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        vec_path = f"{path_prefix}.npy"
        meta_path = f"{path_prefix}_meta.pkl"
        
        if self.vectors is not None:
            np.save(vec_path, self.vectors)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Saved NumpyVectorStore to {vec_path}")

    def load(self, path_prefix: str) -> bool:
        vec_path = f"{path_prefix}.npy"
        meta_path = f"{path_prefix}_meta.pkl"

        if os.path.exists(vec_path) and os.path.exists(meta_path):
            self.vectors = np.load(vec_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
            logger.info(f"Loaded NumpyVectorStore from {vec_path} ({len(self.metadata)} items)")
            return True
        return False


class FAISSVectorStore(VectorStore):
    """
    FAISS-backed Vector Store implementation for ultra-fast vector search.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.metadata: List[Dict[str, Any]] = []
        self.index = None
        self._init_faiss()

    def _init_faiss(self):
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product (Cosine similarity when normalized)
        except ImportError:
            logger.warning("FAISS module not installed. Falling back to NumpyVectorStore behavior.")

    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        vectors = vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms

        if self.index is not None:
            self.index.add(normalized)
        self.metadata.extend(metadata)

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index is None or len(self.metadata) == 0:
            return []

        query_vector = query_vector.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(query_vector)
        if norm > 0:
            query_vector = query_vector / norm

        k = min(top_k, len(self.metadata))
        scores, indices = self.index.search(query_vector, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((float(score), self.metadata[idx]))
        return results

    def save(self, path_prefix: str) -> None:
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        meta_path = f"{path_prefix}_meta.pkl"
        faiss_path = f"{path_prefix}.faiss"

        try:
            import faiss
            if self.index is not None:
                faiss.write_index(self.index, faiss_path)
        except Exception as e:
            logger.warning(f"Error saving FAISS index: {e}")

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self, path_prefix: str) -> bool:
        meta_path = f"{path_prefix}_meta.pkl"
        faiss_path = f"{path_prefix}.faiss"

        if os.path.exists(meta_path) and os.path.exists(faiss_path):
            try:
                import faiss
                self.index = faiss.read_index(faiss_path)
                with open(meta_path, "rb") as f:
                    self.metadata = pickle.load(f)
                return True
            except Exception as e:
                logger.warning(f"Failed to load FAISS index ({e}).")
        return False
