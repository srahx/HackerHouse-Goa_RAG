"""
BM25 Lexical Retrieval Store.
Uses rank_bm25 for fast keyword matching and term weighting.
"""
import os
import pickle
import re
import logging
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def tokenize_text(text: str) -> List[str]:
    """Simple multilingual lowercased tokenization."""
    return re.findall(r'\w+', text.lower())


class BM25Store:
    """
    In-memory BM25 lexical retrieval index.
    """

    def __init__(self):
        self.bm25: BM25Okapi = None
        self.corpus_chunks: List[Dict[str, Any]] = []

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        self.corpus_chunks = chunks
        tokenized_corpus = [tokenize_text(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"Built BM25 index over {len(chunks)} text chunks.")

    def search(self, query: str, top_k: int = 20) -> List[Tuple[float, Dict[str, Any]]]:
        if not self.bm25 or not self.corpus_chunks:
            return []

        tokenized_query = tokenize_text(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((float(scores[idx]), self.corpus_chunks[idx]))
        return results

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "corpus": self.corpus_chunks}, f)
        logger.info(f"Saved BM25 index to {file_path}")

    def load(self, file_path: str) -> bool:
        if os.path.exists(file_path):
            try:
                with open(file_path, "rb") as f:
                    data = pickle.load(f)
                    self.bm25 = data["bm25"]
                    self.corpus_chunks = data["corpus"]
                logger.info(f"Loaded BM25 index from {file_path} ({len(self.corpus_chunks)} chunks)")
                return True
            except Exception as e:
                logger.warning(f"Error loading BM25 index: {e}")
        return False
