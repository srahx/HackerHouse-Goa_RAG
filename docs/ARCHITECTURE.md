# Architecture Specification — Voice-Enabled RAG

## Overview
This system implements an end-to-end Voice-Enabled Retrieval-Augmented Generation (RAG) system engineered for Hacker House Goa 2026 (Shortlisting Task 2).
It ingests the **`ai4bharat/MSMARCO-XI`** dataset, processes documents using multiple chunking strategies, combines dense vector search with BM25 keyword retrieval via Reciprocal Rank Fusion (RRF), reranks candidate chunks, validates context coverage, generates grounded answers, and enforces multi-stage safety and hallucination guardrails.

---

## Complete Pipeline Flowchart

```
┌───────────────────────────────────────────────────────────┐
│                      VOICE INPUT                          │
│               (Audio File / Browser Mic)                  │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│                  SPEECH-TO-TEXT PROVIDER                  │
│       (Sarvam STT / MockSTT Development Fallback)         │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│                      QUERY ROUTER                         │
│     (Scope Check, Language Detection, Refusal Rules)       │
└─────────────────────────────┬─────────────────────────────┘
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
   ┌───────────────────────┐     ┌───────────────────────┐
   │ DENSE VECTOR SEARCH   │     │  BM25 KEYWORD SEARCH  │
   │ (SentenceTransformer) │     │     (Rank-BM25)       │
   └───────────┬───────────┘     └───────────┬───────────┘
               └──────────────┬──────────────┘
                              │ (Parallel Execution)
                              ▼
┌───────────────────────────────────────────────────────────┐
│              RECIPROCAL RANK FUSION (RRF)                 │
│         Score(d) = Σ 1 / (k + rank_i(d))  [k=60]          │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│                    CROSS-RERANKER                         │
│           (Top-10 candidates → Top-5 chunks)             │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│            PROMPT INJECTION & CONTEXT GUARD               │
│        (XML Boundary Isolation & Minimum Score Floor)     │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│                    LLM GENERATOR                          │
│      (Grounded System Prompting via Groq/OpenAI/Local)    │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│                 GROUNDEDNESS VALIDATOR                    │
│   (Claim N-Gram Verification → Strict Regen on Failure)   │
└─────────────────────────────┬─────────────────────────────┘
               ┌──────────────┴──────────────┐
               ▼                             ▼
        [PASS: GROUNDED]             [FAIL: REFUSE]
               │                             │
               ▼                             ▼
     Return Verified Answer          Return Refusal Notice
```

---

## Key Subsystems & Design Choices

### 1. Speech-to-Text (STT) Abstraction
- Abstract `SpeechToTextProvider` decouples business logic from vendor APIs.
- `SarvamSTTProvider`: Direct API integration using Sarvam AI Saarika v1 model (`SARVAM_API_KEY`).
- `MockSTTProvider`: Offline development fallback ensuring developers can test locally without API keys.

### 2. Multi-Strategy Ingestion Engine
- **Strategy A (Semantic Chunking)**: Groups full sentences up to 150 words to maintain semantic coherence.
- **Strategy B (Sentence Window)**: Targets individual sentences with $\pm 1$ context window sentence padding.
- **Strategy C (Adaptive Size)**: Short headers kept intact; long paragraphs split semantically.
- **Strategy D (Metadata-Aware)**: Attaches document ID, title, language, source, position, parent document ID, and strategy tags.

### 3. Parallel Hybrid Retrieval & RRF
- Dense Vector Store (`NumpyVectorStore` / `FAISSVectorStore`) using `paraphrase-multilingual-MiniLM-L12-v2`.
- Sparse Lexical Store (`BM25Store`) using `rank_bm25`.
- Async parallel query execution followed by Reciprocal Rank Fusion (RRF) for optimal precision/recall balance.

### 4. Guardrails & Anti-Hallucination
- **Off-Topic Refusal**: Query Router rejects queries outside dataset domain without calling LLM.
- **Insufficient Context Guard**: Filters out chunks below minimum relevance floor; refuses unevidenced queries.
- **Prompt Injection Isolation**: Encapsulates retrieved snippets in strict XML boundaries (`<retrieved_context>`) to neutralize prompt injection instructions.
- **Groundedness Verification**: N-gram claim overlap checker. Triggers 1 strict regeneration if initial output lacks context proof; refuses if still unverified.
