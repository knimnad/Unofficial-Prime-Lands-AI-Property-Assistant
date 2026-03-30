"""
Prime Lands Real Estate Intelligence Platform
=============================================

A production-ready Retrieval-Augmented Generation system for primelands.lk,
following the Zuu Crew AI Standard architecture.

Features:
- Standard RAG with modern LangChain LCEL
- Cache-Augmented Generation (CAG) for instant FAQ responses
- Corrective RAG (CRAG) with confidence-based self-correction
- 5 chunking strategies: semantic, fixed, sliding, parent-child, late-chunk
- Qdrant vector store with one collection per chunking strategy
- Multi-provider LLM support via Groq (default) and OpenRouter
"""

__version__ = "0.1.0"
__author__ = "Prime Lands AI Team"

# Config constants and helpers
from .config import (
    # Paths
    DATA_DIR,
    CRAWL_OUT_DIR,
    VECTOR_DIR,
    MARKDOWN_DIR,
    CACHE_DIR,
    CORPUS_FILE,
    RESULTS_DIR,
    # LLM config
    CHAT_MODEL,
    EMBEDDING_MODEL,
    OPENAI_CHAT_MODEL,
    # Qdrant
    QDRANT_URL,
    QDRANT_VECTOR_SIZE,
    QDRANT_COLLECTIONS,
    # Chunking
    FIXED_CHUNK_SIZE,
    FIXED_CHUNK_OVERLAP,
    SEMANTIC_MAX_CHUNK_SIZE,
    SEMANTIC_MIN_CHUNK_SIZE,
    SLIDING_WINDOW_SIZE,
    SLIDING_STRIDE_SIZE,
    PARENT_CHUNK_SIZE,
    CHILD_CHUNK_SIZE,
    CHILD_OVERLAP,
    LATE_CHUNK_BASE_SIZE,
    LATE_CHUNK_SPLIT_SIZE,
    # Retrieval
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD,
    # CAG
    CAG_CACHE_TTL,
    CAG_CACHE_MAX_SIZE,
    KNOWN_FAQS,
    # CRAG
    CRAG_CONFIDENCE_THRESHOLD,
    CRAG_EXPANDED_K,
    # Helpers
    validate,
    dump,
)

# Domain layer
from .domain import (
    Document,
    Chunk,
    Evidence,
    RAGQuery,
    RAGResponse,
    format_docs,
    calculate_confidence,
    extract_citations,
    truncate_text,
)

# Infrastructure layer
try:
    from .infrastructure import (
        get_chat_llm,
        get_reasoning_llm,
        get_strong_llm,
        get_default_embeddings,
        get_small_embeddings,
    )
except ModuleNotFoundError:
    get_chat_llm = None
    get_reasoning_llm = None
    get_strong_llm = None
    get_default_embeddings = None
    get_small_embeddings = None

# Application layer
try:
    from .application import (
        ChunkingService,
        PrimeLandsWebCrawler,
    )
except ModuleNotFoundError:
    ChunkingService = None
    PrimeLandsWebCrawler = None

__all__ = [
    # Version
    "__version__",
    "__author__",
    # Paths
    "DATA_DIR", "CRAWL_OUT_DIR", "VECTOR_DIR", "MARKDOWN_DIR",
    "CACHE_DIR", "CORPUS_FILE", "RESULTS_DIR",
    # LLM
    "CHAT_MODEL", "EMBEDDING_MODEL", "OPENAI_CHAT_MODEL",
    # Qdrant
    "QDRANT_URL", "QDRANT_VECTOR_SIZE", "QDRANT_COLLECTIONS",
    # Chunking
    "FIXED_CHUNK_SIZE", "FIXED_CHUNK_OVERLAP",
    "SEMANTIC_MAX_CHUNK_SIZE", "SEMANTIC_MIN_CHUNK_SIZE",
    "SLIDING_WINDOW_SIZE", "SLIDING_STRIDE_SIZE",
    "PARENT_CHUNK_SIZE", "CHILD_CHUNK_SIZE", "CHILD_OVERLAP",
    "LATE_CHUNK_BASE_SIZE", "LATE_CHUNK_SPLIT_SIZE",
    # Retrieval
    "TOP_K_RESULTS", "SIMILARITY_THRESHOLD",
    # CAG
    "CAG_CACHE_TTL", "CAG_CACHE_MAX_SIZE", "KNOWN_FAQS",
    # CRAG
    "CRAG_CONFIDENCE_THRESHOLD", "CRAG_EXPANDED_K",
    # Helpers
    "validate", "dump",
    # Domain
    "Document", "Chunk", "Evidence", "RAGQuery", "RAGResponse",
    "format_docs", "calculate_confidence", "extract_citations", "truncate_text",
    # Infrastructure
    "get_chat_llm", "get_reasoning_llm", "get_strong_llm",
    "get_default_embeddings", "get_small_embeddings",
    # Application
    "ChunkingService", "PrimeLandsWebCrawler",
]
