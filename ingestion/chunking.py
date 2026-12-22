"""
Advanced Chunking Engine for RAG Pipeline.
Implements:
- Strategy A: Semantic Chunking (sentence / paragraph boundaries)
- Strategy B: Sentence Window Chunking (sliding window with context)
- Strategy C: Adaptive Size Chunking (dynamic structure-based sizing)
- Strategy D: Metadata-Aware Chunking (attaches full provenance & metadata)
"""
import re
import uuid
from typing import List, Dict, Any, Optional
from pydantic import BaseModel


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    metadata: Dict[str, Any]


class ChunkingEngine:
    """
    Modular engine providing multiple advanced chunking strategies for document processing.
    """

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Split text into sentences using standard regex boundaries."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def semantic_chunking(
        self, text: str, doc_id: str, max_chunk_words: int = 150, overlap_words: int = 30, extra_meta: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Strategy A — Semantic Chunking:
        Groups complete sentences up to max_chunk_words limit to respect semantic boundaries.
        """
        sentences = self._split_into_sentences(text)
        chunks: List[DocumentChunk] = []

        curr_words: List[str] = []
        curr_sentences: List[str] = []
        position = 0

        for sent in sentences:
            sent_words = sent.split()
            if len(curr_words) + len(sent_words) > max_chunk_words and curr_sentences:
                chunk_text = " ".join(curr_sentences)
                c_id = f"{doc_id}_sem_{position}"
                meta = {
                    "doc_id": doc_id,
                    "position": position,
                    "strategy": "semantic",
                    "word_count": len(curr_words),
                    "sentence_count": len(curr_sentences),
                }
                if extra_meta:
                    meta.update(extra_meta)

                chunks.append(DocumentChunk(
                    chunk_id=c_id,
                    document_id=doc_id,
                    text=chunk_text,
                    metadata=meta
                ))
                position += 1

                # Retain overlap sentences
                overlap_count = 0
                new_curr_words = []
                new_curr_sents = []
                for s in reversed(curr_sentences):
                    sw = s.split()
                    if overlap_count + len(sw) <= overlap_words:
                        new_curr_sents.insert(0, s)
                        new_curr_words = sw + new_curr_words
                        overlap_count += len(sw)
                    else:
                        break
                curr_sentences = new_curr_sents
                curr_words = new_curr_words

            curr_sentences.append(sent)
            curr_words.extend(sent_words)

        if curr_sentences:
            chunk_text = " ".join(curr_sentences)
            c_id = f"{doc_id}_sem_{position}"
            meta = {
                "doc_id": doc_id,
                "position": position,
                "strategy": "semantic",
                "word_count": len(curr_words),
                "sentence_count": len(curr_sentences),
            }
            if extra_meta:
                meta.update(extra_meta)

            chunks.append(DocumentChunk(
                chunk_id=c_id,
                document_id=doc_id,
                text=chunk_text,
                metadata=meta
            ))

        return chunks

    def sentence_window_chunking(
        self, text: str, doc_id: str, window_size: int = 1, extra_meta: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Strategy B — Sentence Window Chunking:
        Creates a window around each core sentence with surrounding neighbor sentences for context.
        """
        sentences = self._split_into_sentences(text)
        chunks: List[DocumentChunk] = []

        for i, sent in enumerate(sentences):
            start = max(0, i - window_size)
            end = min(len(sentences), i + window_size + 1)
            window_text = " ".join(sentences[start:end])

            c_id = f"{doc_id}_win_{i}"
            meta = {
                "doc_id": doc_id,
                "target_sentence": sent,
                "position": i,
                "strategy": "sentence_window",
                "window_size": window_size,
            }
            if extra_meta:
                meta.update(extra_meta)

            chunks.append(DocumentChunk(
                chunk_id=c_id,
                document_id=doc_id,
                text=window_text,
                metadata=meta
            ))

        return chunks

    def adaptive_size_chunking(
        self, text: str, doc_id: str, extra_meta: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Strategy C — Adaptive Size Chunking:
        Dynamically adjusts chunk size based on document structure (short headers vs detailed paragraphs).
        """
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [text.strip()]

        chunks: List[DocumentChunk] = []
        position = 0

        for para in paragraphs:
            words = para.split()
            # Adaptive sizing rule: Short paragraph (< 40 words) kept intact; long paragraph split semantically
            if len(words) <= 50:
                c_id = f"{doc_id}_adapt_{position}"
                meta = {
                    "doc_id": doc_id,
                    "position": position,
                    "strategy": "adaptive",
                    "adaptive_type": "short_block",
                    "word_count": len(words)
                }
                if extra_meta:
                    meta.update(extra_meta)

                chunks.append(DocumentChunk(
                    chunk_id=c_id,
                    document_id=doc_id,
                    text=para,
                    metadata=meta
                ))
                position += 1
            else:
                sub_chunks = self.semantic_chunking(para, doc_id=f"{doc_id}_para_{position}", max_chunk_words=100, extra_meta=extra_meta)
                for sc in sub_chunks:
                    sc.metadata["strategy"] = "adaptive"
                    sc.metadata["adaptive_type"] = "long_block"
                    chunks.append(sc)
                position += 1

        return chunks

    def process_document(
        self, document: Dict[str, Any], strategy: str = "semantic"
    ) -> List[DocumentChunk]:
        """
        Strategy D — Metadata-Aware Chunking Wrapper:
        Main entry point that extracts document provenance (title, source, language, doc_id)
        and applies the requested chunking strategy.
        """
        doc_id = str(document.get("document_id") or document.get("doc_id") or uuid.uuid4().hex[:8])
        text = document.get("text") or document.get("passage") or document.get("content") or ""
        
        extra_meta = {
            "title": document.get("title", "MSMARCO Document"),
            "source": document.get("source", "MSMARCO-XI"),
            "language": document.get("language", "en"),
            "parent_document_id": doc_id,
        }

        if strategy == "sentence_window":
            return self.sentence_window_chunking(text, doc_id, window_size=1, extra_meta=extra_meta)
        elif strategy == "adaptive":
            return self.adaptive_size_chunking(text, doc_id, extra_meta=extra_meta)
        else:
            return self.semantic_chunking(text, doc_id, max_chunk_words=150, extra_meta=extra_meta)
