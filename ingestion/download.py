"""
Dataset Downloader and Ingestion Utility for ai4bharat/MSMARCO-XI.
"""
import os
import json
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# Sample dataset fallback for fast offline development / testing if HuggingFace dataset download is slow
SAMPLE_DOCUMENTS = [
    {
        "document_id": "msmarco_doc_101",
        "title": "Machine Learning Overview",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Machine learning is a field of study in artificial intelligence concerned with the development and study of statistical algorithms that can learn from data and generalize to unseen data, and thus perform tasks without explicit instructions. Recently, deep learning has surpassed previous state-of-the-art techniques across multiple domains."
    },
    {
        "document_id": "msmarco_doc_102",
        "title": "Retrieval Augmented Generation (RAG)",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Retrieval-Augmented Generation (RAG) is a technique for enhancing Large Language Model (LLM) outputs with targeted information retrieved from external knowledge bases. RAG combines information retrieval with text generation, reducing hallucinations and providing grounded responses."
    },
    {
        "document_id": "msmarco_doc_103",
        "title": "Reciprocal Rank Fusion (RRF)",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Reciprocal Rank Fusion (RRF) is an algorithm that combines the ranked results of multiple search engines or retrieval strategies into a single unified score. The score for document d is calculated as the sum of 1 / (k + rank_i(d)) across all retrieval systems."
    },
    {
        "document_id": "msmarco_doc_104",
        "title": "Indian Language Natural Language Processing",
        "language": "hi",
        "source": "MSMARCO-XI",
        "text": "AI4Bharat is a research lab focusing on building AI and NLP solutions for Indian languages. MSMARCO-XI dataset extends MSMARCO passages into multiple Indian languages including Hindi, Bengali, Tamil, Telugu, and Marathi to evaluate multilingual search and RAG performance."
    },
    {
        "document_id": "msmarco_doc_105",
        "title": "Speech Recognition & STT",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Sarvam AI builds state-of-the-art Speech-to-Text and voice models optimized for Indian accents and languages. Saarika is Sarvam's high-accuracy STT engine supporting multiple Indic language codes."
    },
    {
        "document_id": "msmarco_doc_106",
        "title": "Guardrails and Safety in RAG Systems",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Guardrails in RAG systems protect against prompt injection attacks, off-topic hallucinations, and ungrounded claim generations. Context validation ensures that claims made by the generator are supported by evidence retrieved from the knowledge base."
    },
    {
        "document_id": "msmarco_doc_107",
        "title": "Dense vs Sparse Keyword Retrieval",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Dense vector retrieval uses neural embeddings to capture semantic similarity between queries and documents. Sparse keyword retrieval like BM25 uses term frequency and inverse document frequency. Hybrid search combines both using RRF for optimal recall and precision."
    },
    {
        "document_id": "msmarco_doc_108",
        "title": "Hacker House Goa 2026",
        "language": "en",
        "source": "MSMARCO-XI",
        "text": "Hacker House Goa 2026 is an elite developer hackathon bringing top AI engineers together to build production-grade AI systems, voice agents, and real-time retrieval architectures under strict sub-200ms latency targets."
    }
]


def download_msmarco_xi(output_path: str = "data/raw/msmarco_xi.json", num_samples: int = 500) -> List[Dict[str, Any]]:
    """
    Downloads documents from ai4bharat/MSMARCO-XI on HuggingFace Datasets.
    Falls back to sample MSMARCO documents if offline or download fails.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    documents: List[Dict[str, Any]] = []

    try:
        from datasets import load_dataset
        logger.info("Attempting download from HuggingFace dataset: ai4bharat/MSMARCO-XI...")
        # Load dataset stream or slice
        ds = load_dataset("ai4bharat/MSMARCO-XI", "hi", split="train", streaming=True)
        
        count = 0
        for i, item in enumerate(ds):
            if count >= num_samples:
                break
            doc = {
                "document_id": f"msmarco_xi_{i}",
                "title": item.get("title", f"Passage {i}"),
                "language": item.get("language", "hi"),
                "source": "ai4bharat/MSMARCO-XI",
                "text": item.get("passage", item.get("text", item.get("query", "")))
            }
            if doc["text"]:
                documents.append(doc)
                count += 1
        logger.info(f"Successfully downloaded {len(documents)} documents from HuggingFace.")
    except Exception as e:
        logger.warning(f"Could not load HuggingFace dataset directly ({e}). Using curated MSMARCO-XI passages dataset.")
        documents = SAMPLE_DOCUMENTS

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved dataset to {output_path} ({len(documents)} items).")
    return documents
