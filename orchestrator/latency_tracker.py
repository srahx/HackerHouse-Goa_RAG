"""
Latency Tracker for Measuring Stage-by-Stage Performance.
Target: Full pipeline < 200 ms.
"""
import time
from typing import Dict
from pydantic import BaseModel


class LatencyMetrics(BaseModel):
    stt_ms: float = 0.0
    routing_ms: float = 0.0
    retrieval_ms: float = 0.0
    rrf_ms: float = 0.0
    reranking_ms: float = 0.0
    generation_ms: float = 0.0
    guardrail_ms: float = 0.0
    total_ms: float = 0.0


class LatencyTracker:
    def __init__(self):
        self.metrics: Dict[str, float] = {}
        self.start_times: Dict[str, float] = {}
        self.pipeline_start = time.perf_counter()

    def start_stage(self, stage_name: str) -> None:
        self.start_times[stage_name] = time.perf_counter()

    def stop_stage(self, stage_name: str) -> float:
        if stage_name in self.start_times:
            elapsed = (time.perf_counter() - self.start_times[stage_name]) * 1000.0
            self.metrics[f"{stage_name}_ms"] = round(elapsed, 2)
            return elapsed
        return 0.0

    def finalize(self) -> LatencyMetrics:
        total = (time.perf_counter() - self.pipeline_start) * 1000.0
        self.metrics["total_ms"] = round(total, 2)
        return LatencyMetrics(**self.metrics)
