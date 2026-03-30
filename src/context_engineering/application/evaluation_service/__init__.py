"""
Evaluation services for benchmarking retrieval behaviour.

Currently implemented:
    - Fair chunking-strategy comparison driven by judged sources
"""

from .chunking import (
    EvaluationCase,
    FairChunkingBenchmarkService,
    LateChunkRetriever,
    ParentChildRetriever,
    load_benchmark_cases,
    recommend_strategy,
    save_results,
)

__all__ = [
    "EvaluationCase",
    "FairChunkingBenchmarkService",
    "LateChunkRetriever",
    "ParentChildRetriever",
    "load_benchmark_cases",
    "recommend_strategy",
    "save_results",
]
