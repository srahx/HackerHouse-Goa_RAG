<<<<<<< HEAD
# ⚡ Production Voice-Enabled RAG — Hacker House Goa 2026

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Sarvam AI](https://img.shields.io/badge/STT-Sarvam%20AI-purple.svg)](https://www.sarvam.ai/)
[![Sub-200ms Latency](https://img.shields.io/badge/Latency-%3C%20200ms-brightgreen.svg)]()

Production-Grade Voice-Enabled Retrieval-Augmented Generation (RAG) system built for **Hacker House Goa 2026 (Shortlisting Task 2)** using the **`ai4bharat/MSMARCO-XI`** dataset.

---

## 🌟 Key Features & Pipeline Architecture

```
Voice Input ➔ Sarvam STT ➔ Query Router ➔ Dense+BM25 Hybrid Retrieval ➔ RRF Fusion ➔ Reranker ➔ Guardrails ➔ Grounded Answer
```

1. **Sarvam AI STT Integration**: Native support for `SARVAM_API_KEY` (Saarika STT model) with transparent offline development fallback (`MockSTTProvider`).
2. **Advanced Multi-Strategy Chunking**:
   - **Strategy A (Semantic Chunking)**: Paragraph and sentence boundaries.
   - **Strategy B (Sentence Window)**: Sliding target sentence window with $\pm 1$ context padding.
   - **Strategy C (Adaptive Size)**: Dynamic sizing based on document length and structure.
   - **Strategy D (Metadata-Aware)**: Rich provenance tracking (`chunk_id`, `doc_id`, `title`, `source`, `language`, `position`).
3. **Parallel Hybrid Search & Reciprocal Rank Fusion (RRF)**:
   - Dense vector retrieval (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
   - Sparse lexical retrieval (`rank-bm25`).
   - Reciprocal Rank Fusion scoring: $RRF(d) = \sum \frac{1}{k + rank_i(d)}$.
   - Cross-Encoder Candidate Reranker.
4. **Strict Safety & Anti-Hallucination Guardrails**:
   - **Off-Topic Refusal**: Blocks out-of-scope queries before retrieval.
   - **Insufficient Context Guard**: Filters low-relevance passages and refuses unevidenced prompts.
   - **Prompt Injection Isolation**: XML boundary wrapping (`<retrieved_context>`) to neutralize prompt injection attacks inside retrieved documents.
   - **Groundedness Claim Verification**: N-gram claim checker with 1 strict regeneration fallback.
5. **Sub-200ms Latency Optimization**: In-memory vectorized search, parallel async retrieval, model pre-warming, and latency tracking per stage.
6. **Automated Benchmark & Evaluation Suite**: Measures P50, P70, P100, Min, Max, Groundedness %, and Refusal Accuracy.
7. **Hackathon-Ready Interactive Web Dashboard**: Dark-mode glassmorphic interface with mic recording animation, live pipeline stepper, latency cards, and citation drawer.

---

## 🚀 Quick Start Guide

### 1. Installation
```bash
git clone https://github.com/your-username/voice-rag-goa-2026.git
cd voice-rag-goa-2026

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Variables
Copy `.env.example` to `.env` and set your credentials:
```bash
cp .env.example .env
```

```ini
SARVAM_API_KEY=your_sarvam_api_key_here
LLM_PROVIDER=groq
LLM_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
```

### 3. Ingestion & Indexing
```bash
python scripts/download_dataset.py
python scripts/build_index.py
```

### 4. Run Server & Web Dashboard
```bash
python scripts/start.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## 🧪 Running Benchmarks & Tests

Run automated unit and integration tests:
```bash
pytest tests/ -v
```

Run benchmark suite (P50, P70, P100 latency report):
```bash
python benchmark/run_benchmark.py
```

---

## 🐳 Docker Deployment

```bash
docker compose up --build
```

---

## 📁 Repository Structure

```
├── backend/            # FastAPI app & endpoints (/api/query, /health, /metrics, /api/config)
├── stt/                # Sarvam STT & Mock STT Providers
├── ingestion/          # Advanced Chunking Engine & Ingestion Pipeline
├── retrieval/          # FAISS/Numpy VectorStore, BM25, Hybrid RRF Search, Reranker
├── generation/         # Query Router, System Prompts & LLM Generator
├── guardrails/         # Safety, Prompt Injection, Context Validation & Groundedness
├── orchestrator/       # RAG Pipeline Harness & Stage Latency Tracker
├── frontend/           # Hackathon Demo Web UI (HTML/CSS/JS)
├── benchmark/          # Automated Benchmark Runner & Test Dataset Cases
├── scripts/            # Executable scripts (download_dataset.py, build_index.py, start.py)
├── tests/              # Automated Pytest suite
├── docs/               # Architecture, Benchmarks, Setup documentation
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 📄 License
MIT License. Built for Hacker House Goa 2026.
=======
# HackerHouse-Goa_RAG
>>>>>>> 4be8945b42d73d2befb41843a271c71d108d9ef3
