"""
Detailed Quality & Retrieval Hit-Rate Evaluator.
Measures Retrieval Hit Rate @ 5, Guardrail Sensitivity, and Groundedness.
"""
import os
import sys
import json
import asyncio
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmark.run_benchmark import run_benchmark

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Running detailed evaluation suite...")
    asyncio.run(run_benchmark(num_runs=100))
