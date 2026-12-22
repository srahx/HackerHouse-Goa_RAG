# Setup & Running Guide

## Prerequisites
- Python 3.10+ (or Python 3.14)
- Node.js (Optional, frontend served via FastAPI)
- Docker & Docker Compose (Optional)

---

## Environment Configuration
Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set your API keys:
```ini
SARVAM_API_KEY=your_sarvam_api_key_here
LLM_PROVIDER=groq
LLM_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile
```

---

## Local Setup (Virtual Environment)

1. Create Virtual Environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install Dependencies:
```bash
pip install -r requirements.txt
```

3. Ingest Dataset & Build Indexes:
```bash
python scripts/download_dataset.py
python scripts/build_index.py
```

4. Run Backend & Web Dashboard:
```bash
python scripts/start.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## Running Benchmarks & Tests

Run Automated Unit & Integration Tests:
```bash
pytest tests/ -v
```

Run Performance & Latency Benchmark:
```bash
python benchmark/run_benchmark.py
```

---

## Docker Deployment

Build and start system with Docker Compose:
```bash
docker compose up --build
```
Access dashboard at `http://localhost:8000`.
