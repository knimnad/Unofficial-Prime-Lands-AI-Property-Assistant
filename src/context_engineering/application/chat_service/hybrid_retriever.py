"""
Hybrid retrieval pipeline for the Prime Lands Real Estate Intelligence Platform.

Pipeline (executed in order):
  1. BM25Retriever          — keyword / sparse matching (in-memory, rank_bm25)
  2. QdrantVectorStore      — dense semantic search (Qwen3-Embedding-0.6B, 1024 dims)
  3. EnsembleRetriever(RRF) — Reciprocal Rank Fusion merges both ranked lists
  4. CrossEncoderReranker   — BAAI/bge-reranker-v2-m3 scores query+chunk pairs
  5. ContextualCompressionRetriever — wraps EnsembleRetriever + reranker

Visual:
    Query
      ├── BM25Retriever ──────────────────────────┐
      └── QdrantVectorStore.as_retriever() ───────┴── EnsembleRetriever (RRF)
                                                              │
                                                  CrossEncoderReranker
                                                              │
                                                    Top-N chunks → LLM

Usage:
    from context_engineering.application.chat_service.hybrid_retriever import (
        build_hybrid_retriever,
        HybridRetrieverConfig,
    )

    retriever = build_hybrid_retriever(
        documents=chunks,          # list of LangChain Document objects
        collection_name="primelands_semantic",
    )
    results = retriever.invoke("3 bedroom house in Malabe under 50 million")
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document

from context_engineering.config import (
    EMBEDDING_DEVICE,
    HYBRID_BM25_TOP_K,
    HYBRID_DENSE_TOP_K,
    HYBRID_ENSEMBLE_WEIGHTS,
    HYBRID_RERANKER_MODEL,
    HYBRID_RERANKER_TOP_N,
    QDRANT_API_KEY,
    QDRANT_COLLECTIONS,
    QDRANT_MODE,
    QDRANT_URL,
    VECTOR_DIR,
)
from context_engineering.infrastructure.llm_providers.embeddings import (
    get_default_embeddings,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration Dataclass
# ============================================================================

@dataclass
class HybridRetrieverConfig:
    """Configuration for the hybrid retrieval pipeline.

    All defaults come from config.yaml via config.py constants — override
    only what you need for a specific experiment.

    Attributes:
        bm25_top_k: Number of candidates BM25 returns before fusion.
        dense_top_k: Number of candidates Qdrant dense search returns before fusion.
        ensemble_weights: [bm25_weight, dense_weight]. Must sum to 1.0.
        reranker_model: HuggingFace cross-encoder model ID.
        reranker_top_n: Number of chunks kept after reranking (sent to LLM).
        reranker_device: Torch device for the cross-encoder (cpu / cuda / mps).
        qdrant_url: Qdrant server URL.
        qdrant_api_key: Qdrant API key (None for local instance).
        collection_name: Qdrant collection to search.
    """
    bm25_top_k: int = HYBRID_BM25_TOP_K
    dense_top_k: int = HYBRID_DENSE_TOP_K
    ensemble_weights: List[float] = field(
        default_factory=lambda: list(HYBRID_ENSEMBLE_WEIGHTS)
    )
    reranker_model: str = HYBRID_RERANKER_MODEL
    reranker_top_n: int = HYBRID_RERANKER_TOP_N
    reranker_device: str = EMBEDDING_DEVICE
    qdrant_url: str = QDRANT_URL
    qdrant_api_key: Optional[str] = QDRANT_API_KEY
    qdrant_path: Optional[str] = str(VECTOR_DIR) if QDRANT_MODE == "local" else None
    qdrant_client: Optional[object] = None  # pre-built QdrantClient; reuses its lock
    embedding_device: Optional[str] = EMBEDDING_DEVICE
    collection_name: str = QDRANT_COLLECTIONS.get("semantic", "primelands_semantic")


# ============================================================================
# Step 1 — BM25 Retriever
# ============================================================================

def _build_bm25_retriever(documents: List[Document], top_k: int):
    """Build an in-memory BM25 retriever from a list of Documents.

    Args:
        documents: All property chunks to index.
        top_k: Number of candidates to return per query.

    Returns:
        A configured ``BM25Retriever`` instance.

    Raises:
        ImportError: If ``rank_bm25`` is not installed.
    """
    try:
        from langchain_community.retrievers import BM25Retriever
    except ImportError as exc:
        raise ImportError(
            "rank_bm25 is required for BM25 retrieval. "
            "Run: pip install rank-bm25"
        ) from exc

    logger.info("Building BM25 index over %d documents (top_k=%d)", len(documents), top_k)
    retriever = BM25Retriever.from_documents(documents)
    retriever.k = top_k
    return retriever


# ============================================================================
# Step 2 — Qdrant Dense Retriever
# ============================================================================

def _build_dense_retriever(
    collection_name: str,
    qdrant_url: str,
    qdrant_api_key: Optional[str],
    top_k: int,
    qdrant_path: Optional[str] = None,
    qdrant_client=None,
    embedding_device: Optional[str] = None,
):
    """Build a Qdrant dense vector retriever.

    Args:
        collection_name: Qdrant collection to search.
        qdrant_url: Qdrant server URL (used when qdrant_path is None).
        qdrant_api_key: API key (``None`` for local instance).
        top_k: Number of candidates to return per query.
        qdrant_path: Local filesystem path for embedded Qdrant storage.
            When set, takes precedence over qdrant_url (no server needed).

    Returns:
        A ``VectorStoreRetriever`` backed by Qdrant.

    Raises:
        ImportError: If ``langchain-qdrant`` is not installed.
    """
    try:
        from langchain_qdrant import QdrantVectorStore
    except ImportError as exc:
        raise ImportError(
            "langchain-qdrant is required for dense retrieval. "
            "Run: pip install langchain-qdrant"
        ) from exc

    embeddings = get_default_embeddings(device=embedding_device) if embedding_device else get_default_embeddings()

    if qdrant_client is not None:
        # Re-use a pre-built client so we never open a second file lock.
        logger.info(
            "Connecting to Qdrant (shared client) collection='%s' (top_k=%d)",
            collection_name, top_k,
        )
        try:
            vector_store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                embedding=embeddings,
            )
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise RuntimeError(
                    "Qdrant storage is locked by another kernel (e.g. notebook 02). "
                    "Fix: open notebook 02 → Kernel menu → Shut Down Kernel, then re-run this cell."
                ) from e
            raise
    elif qdrant_path:
        logger.info(
            "Connecting to Qdrant (local) collection='%s' path='%s' (top_k=%d)",
            collection_name, qdrant_path, top_k,
        )
        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name=collection_name,
            path=qdrant_path,
        )
    else:
        logger.info(
            "Connecting to Qdrant (server) collection='%s' url='%s' (top_k=%d)",
            collection_name, qdrant_url, top_k,
        )
        vector_store = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name=collection_name,
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
    return vector_store.as_retriever(search_kwargs={"k": top_k})


# ============================================================================
# Step 3 — EnsembleRetriever (RRF fusion)
# ============================================================================

def _build_ensemble_retriever(
    bm25_retriever,
    dense_retriever,
    weights: List[float],
):
    """Combine BM25 and dense retrievers using Reciprocal Rank Fusion.

    Args:
        bm25_retriever: BM25Retriever instance.
        dense_retriever: Qdrant VectorStoreRetriever instance.
        weights: [bm25_weight, dense_weight].

    Returns:
        An ``EnsembleRetriever`` that applies RRF internally.
    """
    # LangChain <1.0 exposed this in `langchain.retrievers`.
    # LangChain 1.x moved classic retrievers under `langchain_classic.retrievers`.
    try:
        from langchain.retrievers import EnsembleRetriever  # type: ignore
    except ModuleNotFoundError:
        from langchain_classic.retrievers import EnsembleRetriever  # type: ignore

    logger.info(
        "Building EnsembleRetriever (RRF) with weights bm25=%.2f dense=%.2f",
        weights[0], weights[1],
    )
    return EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=weights,
    )


# ============================================================================
# Step 4+5 — CrossEncoderReranker + ContextualCompressionRetriever
# ============================================================================

def _build_reranker_retriever(
    base_retriever,
    reranker_model: str,
    top_n: int,
    device: str,
):
    """Wrap the ensemble retriever with a cross-encoder reranker.

    Uses ``BAAI/bge-reranker-v2-m3`` by default — multilingual, handles
    Sinhala/Tamil place names and mixed Sri Lankan English.

    Args:
        base_retriever: The upstream EnsembleRetriever (RRF output).
        reranker_model: HuggingFace cross-encoder model ID.
        top_n: Number of chunks to keep after reranking.
        device: Torch device (``"cpu"``, ``"cuda"``, ``"mps"``).

    Returns:
        A ``ContextualCompressionRetriever`` that applies cross-encoder
        reranking on top of the ensemble retriever.

    Raises:
        ImportError: If ``sentence-transformers`` is not installed.
    """
    # Same compatibility split as EnsembleRetriever above.
    try:
        from langchain.retrievers.document_compressors import CrossEncoderReranker  # type: ignore
        from langchain.retrievers import ContextualCompressionRetriever  # type: ignore
    except ModuleNotFoundError:
        from langchain_classic.retrievers.document_compressors import CrossEncoderReranker  # type: ignore
        from langchain_classic.retrievers import ContextualCompressionRetriever  # type: ignore

    try:
        # Preferred on modern LangChain: wrapper implementing BaseCrossEncoder
        # expected by CrossEncoderReranker validation.
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    except ImportError as exc:
        raise ImportError(
            "langchain-community is required for cross-encoder reranking wrappers. "
            "Run: pip install langchain-community"
        ) from exc

    logger.info(
        "Loading cross-encoder reranker '%s' on device='%s' (top_n=%d)",
        reranker_model, device, top_n,
    )

    try:
        # Keep device explicit for GPU acceleration when available.
        cross_encoder = HuggingFaceCrossEncoder(
            model_name=reranker_model,
            model_kwargs={"device": device},
        )
    except TypeError:
        # Fallback for older signatures that don't accept model_kwargs.
        cross_encoder = HuggingFaceCrossEncoder(model_name=reranker_model)

    compressor = CrossEncoderReranker(model=cross_encoder, top_n=top_n)

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )


# ============================================================================
# Public Factory
# ============================================================================

def build_hybrid_retriever(
    documents: List[Document],
    collection_name: Optional[str] = None,
    config: Optional[HybridRetrieverConfig] = None,
):
    """Build the full hybrid retrieval pipeline.

    Assembles all four steps in order:
        BM25  +  Qdrant dense  →  EnsembleRetriever (RRF)  →  CrossEncoderReranker

    Args:
        documents: All property chunk ``Document`` objects. Used to build
            the in-memory BM25 index AND must already be stored in Qdrant
            (the dense retriever queries Qdrant directly; it doesn't insert).
        collection_name: Qdrant collection to query. Overrides the value in
            ``config``. Defaults to ``QDRANT_COLLECTIONS["semantic"]``.
        config: Optional ``HybridRetrieverConfig``. Falls back to
            all defaults from config.yaml when not provided.

    Returns:
        A ``ContextualCompressionRetriever`` — LCEL-compatible, can be
        used directly in a ``RunnableParallel`` or pipe (``|``) chain.

    Raises:
        ValueError: If ``documents`` is empty.
        ImportError: If required packages are missing.

    Examples:
        # Basic usage
        retriever = build_hybrid_retriever(documents=chunks)
        results = retriever.invoke("3 bed house Malabe 50 million")

        # Use a different collection (e.g. fixed-size chunks)
        retriever = build_hybrid_retriever(
            documents=chunks,
            collection_name="primelands_fixed",
        )

        # Override reranker settings
        cfg = HybridRetrieverConfig(reranker_top_n=6, reranker_device="cuda")
        retriever = build_hybrid_retriever(documents=chunks, config=cfg)
    """
    if not documents:
        raise ValueError("Cannot build hybrid retriever: documents list is empty.")

    cfg = config or HybridRetrieverConfig()
    if collection_name:
        cfg.collection_name = collection_name

    logger.info(
        "Building hybrid retriever | collection=%s docs=%d",
        cfg.collection_name, len(documents),
    )

    try:
        # Step 1 — BM25 (keyword)
        bm25 = _build_bm25_retriever(documents, top_k=cfg.bm25_top_k)

        # Step 2 — Qdrant dense (semantic)
        dense = _build_dense_retriever(
            collection_name=cfg.collection_name,
            qdrant_url=cfg.qdrant_url,
            qdrant_api_key=cfg.qdrant_api_key,
            top_k=cfg.dense_top_k,
            qdrant_path=cfg.qdrant_path,
            qdrant_client=cfg.qdrant_client,
            embedding_device=cfg.embedding_device,
        )

        # Step 3 — RRF fusion
        ensemble = _build_ensemble_retriever(
            bm25_retriever=bm25,
            dense_retriever=dense,
            weights=cfg.ensemble_weights,
        )

        # Steps 4+5 — Cross-encoder reranker
        retriever = _build_reranker_retriever(
            base_retriever=ensemble,
            reranker_model=cfg.reranker_model,
            top_n=cfg.reranker_top_n,
            device=cfg.reranker_device,
        )

        logger.info("Hybrid retriever ready.")
        return retriever

    except Exception as e:
        logger.error("Failed to build hybrid retriever: %s", e, exc_info=True)
        raise


__all__ = [
    "HybridRetrieverConfig",
    "build_hybrid_retriever",
]
