"""
Ingest documents service — crawling, chunking, and indexing for Prime Lands.

Exports:
- PrimeLandsWebCrawler: Async Playwright crawler for https://www.primelands.lk
- ChunkingService: Unified interface for all 5 chunking strategies
- Individual chunking functions for direct use in notebooks
- count_tokens: Token counting utility (tiktoken-based)
"""

from .web_crawler import PrimeLandsWebCrawler
from .chunkers import (
    ChunkingService,
    semantic_chunk,
    fixed_chunk,
    sliding_chunk,
    parent_child_chunk,
    late_chunk_index,
    late_chunk_split,
    count_tokens,
)

__all__ = [
    # Crawlers
    "PrimeLandsWebCrawler",
    # Chunking service
    "ChunkingService",
    # Individual chunking functions
    "semantic_chunk",
    "fixed_chunk",
    "sliding_chunk",
    "parent_child_chunk",
    "late_chunk_index",
    "late_chunk_split",
    # Utilities
    "count_tokens",
]
