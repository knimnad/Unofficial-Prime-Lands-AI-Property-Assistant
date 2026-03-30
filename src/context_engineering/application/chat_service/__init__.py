"""
Chat service — RAG, CAG, CRAG, and Smart Router for property Q&A.

Architecture (Smart Router):
    User Query → ROUTER
                    ├── Cache Hit? → Instant Answer (CAG)
                    │
                    No → Run RAG (hybrid retrieval)
                    │
                    ├── Confidence High? → Return & Cache
                    │
                    No → Trigger CRAG (Correction Loop) → Return & Cache

Components:
- RAGService: Hybrid retrieval (BM25 + dense → RRF → reranker) + LLM generation
- CAGService: Semantic cache layer (FAQs + history with 24h TTL)
- CAGCache: Two-tier semantic similarity cache (NumPy cosine)
- CRAGService: Self-correcting retrieval with confidence scoring
- SmartRouter: The Brain — routes queries through CAG → RAG → CRAG
- HybridRetrieverConfig: Config dataclass for hybrid retrieval pipeline
- build_hybrid_retriever: Factory for the 4-step hybrid retriever
- build_rag_chain: Factory for the LCEL RAG chain
"""

from .cag_cache import CAGCache
from .cag_service import CAGService
from .crag_service import CRAGService
from .hybrid_retriever import HybridRetrieverConfig, build_hybrid_retriever
from .rag_service import RAGService, build_rag_chain
from .smart_router import SmartRouter

__all__ = [
    # Smart Router (main entry point)
    "SmartRouter",
    # Core services
    "RAGService",
    "CAGService",
    "CRAGService",
    # Cache
    "CAGCache",
    # Hybrid retrieval
    "HybridRetrieverConfig",
    "build_hybrid_retriever",
    # Chain factory
    "build_rag_chain",
]
