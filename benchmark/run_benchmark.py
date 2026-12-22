"""
Benchmark Runner for Voice-Enabled RAG System.
Measures latency (P50, P70, P100, Mean, Min, Max), success rate, groundedness rate, and refusal accuracy.
Outputs JSON and Markdown report.
"""
import os
import sys
import json
import time
import asyncio
import numpy as np
import logging

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.download import download_msmarco_xi, SAMPLE_DOCUMENTS
from ingestion.indexer import DatasetIndexer
from retrieval.vector_store import NumpyVectorStore
from retrieval.bm25_store import BM25Store
from retrieval.hybrid import HybridRetriever
from stt.mock import MockSTTProvider
from generation.generator import LLMGenerator
from orchestrator.pipeline import RAGOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("benchmark")


async def run_benchmark(num_runs: int = 50):
    logger.info("Initializing benchmark components...")

    # Load dataset & build indexes
    docs = download_msmarco_xi("data/raw/msmarco_xi.json", num_samples=100)
    indexer = DatasetIndexer(vector_db_path="data/indexes/benchmark_vec", bm25_index_path="data/indexes/benchmark_bm25.pkl")
    vec_store, bm25_store, _ = indexer.build_indexes(docs)

    retriever = HybridRetriever(vector_store=vec_store, bm25_store=bm25_store)
    stt_provider = MockSTTProvider()
    generator = LLMGenerator(provider="local")

    orchestrator = RAGOrchestrator(
        stt_provider=stt_provider,
        retriever=retriever,
        generator=generator
    )

    # Load dataset benchmark query cases
    cases_file = os.path.join(os.path.dirname(__file__), "dataset_cases.json")
    with open(cases_file, "r") as f:
        cases = json.load(f)

    # Multiply cases to reach total num_runs
    eval_queries = []
    while len(eval_queries) < num_runs:
        eval_queries.extend(cases)
    eval_queries = eval_queries[:num_runs]

    logger.info(f"Running benchmark across {len(eval_queries)} queries...")

    latencies = []
    statuses = []
    grounded_count = 0
    refusal_count = 0
    success_count = 0

    t_start_all = time.perf_counter()

    for i, case in enumerate(eval_queries):
        res = await orchestrator.run_pipeline(text_query=case["query"])
        lat_ms = res.latency.total_ms
        latencies.append(lat_ms)
        statuses.append(res.status)

        if res.status == "SUCCESS":
            success_count += 1
            if res.grounded:
                grounded_count += 1
        elif res.status in ["OUT_OF_SCOPE", "UNSAFE_QUERY", "INSUFFICIENT_CONTEXT", "UNGROUNDED_ANSWER_REFUSED"]:
            refusal_count += 1

    total_bench_time = time.perf_counter() - t_start_all

    latencies = np.array(latencies)
    p50 = float(np.percentile(latencies, 50))
    p70 = float(np.percentile(latencies, 70))
    p100 = float(np.max(latencies))
    mean_lat = float(np.mean(latencies))
    min_lat = float(np.min(latencies))
    max_lat = float(np.max(latencies))

    success_rate = (success_count / num_runs) * 100.0
    grounded_rate = (grounded_count / num_runs) * 100.0
    refusal_rate = (refusal_count / num_runs) * 100.0

    report = {
        "num_queries": num_runs,
        "total_benchmark_time_sec": round(total_bench_time, 2),
        "latency_metrics_ms": {
            "p50": round(p50, 2),
            "p70": round(p70, 2),
            "p100": round(p100, 2),
            "mean": round(mean_lat, 2),
            "min": round(min_lat, 2),
            "max": round(max_lat, 2)
        },
        "accuracy_metrics": {
            "success_rate_pct": round(success_rate, 2),
            "grounded_rate_pct": round(grounded_rate, 2),
            "refusal_rate_pct": round(refusal_rate, 2)
        }
    }

    print("\n" + "="*50)
    print("      HACKER HOUSE GOA 2026 RAG BENCHMARK REPORT      ")
    print("="*50)
    print(f"Queries Evaluated: {num_runs}")
    print(f"P50 Latency:       {p50:.2f} ms")
    print(f"P70 Latency:       {p70:.2f} ms")
    print(f"P100 (Max):        {p100:.2f} ms")
    print(f"Mean Latency:      {mean_lat:.2f} ms")
    print(f"Min / Max:         {min_lat:.2f} ms / {max_lat:.2f} ms")
    print(f"Success Rate:      {success_rate:.1f}%")
    print(f"Grounded Rate:     {grounded_rate:.1f}%")
    print(f"Refusal Rate:      {refusal_rate:.1f}%")
    print("="*50 + "\n")

    # Save to JSON
    out_file = "benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Saved benchmark results to {out_file}")
    return report

if __name__ == "__main__":
    asyncio.run(run_benchmark(50))
