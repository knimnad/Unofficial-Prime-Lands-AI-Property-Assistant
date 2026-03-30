"""
Application layer — services and use cases for the Prime Lands RAG system.

Contains:
- ingest_documents_service: Crawling (Playwright), chunking (5 strategies), indexing
- chat_service: RAGService, CAGService, CRAGService
- evaluation_service: Performance metrics and comparison outputs
"""

try:
    from .ingest_documents_service import (
        ChunkingService,
        PrimeLandsWebCrawler,
    )
except ModuleNotFoundError:
    # Optional crawling dependencies (for example Playwright) are not
    # required for retrieval/evaluation workflows.
    ChunkingService = None
    PrimeLandsWebCrawler = None

from .chat_service import (
    RAGService,
    CAGService,
    CRAGService,
    CAGCache,
    build_rag_chain,
)

__all__ = [
    # Ingest services
    "ChunkingService",
    "PrimeLandsWebCrawler",
    # Chat services
    "RAGService",
    "CAGService",
    "CRAGService",
    "CAGCache",
    "build_rag_chain",
]
