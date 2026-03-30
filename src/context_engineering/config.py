"""
Application configuration for the Prime Lands Real Estate Intelligence Platform.

Loads settings from config/config.yaml and config/models.yaml at import time.
Secrets (API keys) are loaded from environment variables ONLY — never from YAML.

CONFIGURATION HIERARCHY
=======================
  .env                  → API keys / secrets
  config/config.yaml    → runtime behaviour (chunking, retrieval, crawling, ...)
  config/models.yaml    → LLM / embedding model names per provider and tier
  This module (config.py) → single source of truth; all other modules import from here
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# ============================================================================
# Project Paths
# ============================================================================

# src/context_engineering/config.py → two parents up = project root
_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config"

# ============================================================================
# YAML Loading Helpers
# ============================================================================

def _load_yaml(filename: str) -> Dict[str, Any]:
    """Load a YAML config file from the config/ directory.

    Args:
        filename: Filename inside config/ (e.g. ``"config.yaml"``).

    Returns:
        Parsed dict, or empty dict if the file is missing.
    """
    filepath = _CONFIG_DIR / filename
    if not filepath.exists():
        logger.warning("Config file not found: %s", filepath)
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        logger.error("Failed to parse %s: %s", filename, e, exc_info=True)
        return {}


def _get_nested(d: Dict, *keys: str, default: Any = None) -> Any:
    """Safely traverse a nested dictionary.

    Args:
        d: Root dictionary.
        *keys: Key path to traverse (e.g. ``'chunking', 'fixed', 'chunk_size'``).
        default: Value to return when any key is missing.

    Returns:
        The value at the key path, or ``default``.
    """
    for key in keys:
        if isinstance(d, dict):
            d = d.get(key, default)
        else:
            return default
    return d if d is not None else default


# Load at import time — all constants below read from these dicts
_CONFIG = _load_yaml("config.yaml")
_MODELS = _load_yaml("models.yaml")

# ============================================================================
# Provider Configuration
# ============================================================================

PROVIDER: str = _get_nested(_CONFIG, "provider", "default", default="groq")
MODEL_TIER: str = _get_nested(_CONFIG, "provider", "tier", default="strong")
OPENROUTER_BASE_URL: str = _get_nested(
    _CONFIG, "provider", "openrouter_base_url",
    default="https://openrouter.ai/api/v1",
)

# ============================================================================
# Model Names (resolved from models.yaml)
# ============================================================================

def get_chat_model(provider: Optional[str] = None, tier: Optional[str] = None) -> str:
    """Return the chat model name for the given provider and tier.

    Args:
        provider: Provider key. Defaults to :data:`PROVIDER`.
        tier: Capability tier (``"general"``, ``"strong"``, ``"reason"``).
            Defaults to :data:`MODEL_TIER`.

    Returns:
        Model name string (e.g. ``"llama-3.1-70b-versatile"``).
    """
    p = provider or PROVIDER
    t = tier or MODEL_TIER
    return _get_nested(_MODELS, p, "chat", t, default="openai/gpt-4o-mini")


def get_embedding_model(provider: Optional[str] = None, tier: str = "default") -> str:
    """Return the embedding model name for the given provider and tier.

    Args:
        provider: Provider key. Defaults to :data:`PROVIDER`.
        tier: Embedding tier (``"default"`` or ``"small"``).

    Returns:
        Model name string (e.g. ``"Qwen3-Embedding-0.6B"``).
    """
    p = provider or PROVIDER
    return _get_nested(_MODELS, p, "embedding", tier, default="Qwen3-Embedding-0.6B")


CHAT_MODEL: str = get_chat_model()
EMBEDDING_MODEL: str = get_embedding_model()

# Backward-compat alias
OPENAI_CHAT_MODEL: str = CHAT_MODEL

# ============================================================================
# LLM Defaults
# ============================================================================

LLM_TEMPERATURE: float = _get_nested(_CONFIG, "llm", "temperature", default=0.0)
LLM_MAX_TOKENS: int = _get_nested(_CONFIG, "llm", "max_tokens", default=2000)
LLM_STREAMING: bool = _get_nested(_CONFIG, "llm", "streaming", default=False)

# ============================================================================
# Embedding Defaults
# ============================================================================

EMBEDDING_PROVIDER: str = _get_nested(_CONFIG, "embedding", "provider", default="huggingface")
EMBEDDING_BATCH_SIZE: int = _get_nested(_CONFIG, "embedding", "batch_size", default=100)
EMBEDDING_SHOW_PROGRESS: bool = _get_nested(_CONFIG, "embedding", "show_progress", default=False)
EMBEDDING_DEVICE: str = _get_nested(_CONFIG, "embedding", "device", default="cpu")
EMBEDDING_NORMALIZE: bool = _get_nested(_CONFIG, "embedding", "normalize_embeddings", default=True)

# ============================================================================
# Project Paths
# ============================================================================

DATA_DIR = _PROJECT_ROOT / _get_nested(_CONFIG, "paths", "data_dir", default="data")
VECTOR_DIR = _PROJECT_ROOT / _get_nested(_CONFIG, "paths", "vector_dir", default="data/vectorstore")
MARKDOWN_DIR = _PROJECT_ROOT / _get_nested(
    _CONFIG, "paths", "markdown_dir", default="data/primelands_markdown"
)
CACHE_DIR = _PROJECT_ROOT / _get_nested(_CONFIG, "paths", "cache_dir", default="data/cag_cache")
CORPUS_FILE = _PROJECT_ROOT / _get_nested(
    _CONFIG, "paths", "corpus_file", default="data/primelands_corpus.jsonl"
)
RESULTS_DIR = _PROJECT_ROOT / _get_nested(_CONFIG, "paths", "results_dir", default="data/results")
CRAWL_OUT_DIR = DATA_DIR  # root for crawl outputs

# ============================================================================
# Chunking Configuration
# ============================================================================

# Fixed-size
FIXED_CHUNK_SIZE: int = _get_nested(_CONFIG, "chunking", "fixed", "chunk_size", default=800)
FIXED_CHUNK_OVERLAP: int = _get_nested(_CONFIG, "chunking", "fixed", "chunk_overlap", default=100)

# Semantic
SEMANTIC_MAX_CHUNK_SIZE: int = _get_nested(_CONFIG, "chunking", "semantic", "max_chunk_size", default=1000)
SEMANTIC_MIN_CHUNK_SIZE: int = _get_nested(_CONFIG, "chunking", "semantic", "min_chunk_size", default=200)

# Sliding-window
SLIDING_WINDOW_SIZE: int = _get_nested(_CONFIG, "chunking", "sliding", "window_size", default=512)
SLIDING_STRIDE_SIZE: int = _get_nested(_CONFIG, "chunking", "sliding", "stride_size", default=256)

# Parent-child
PARENT_CHUNK_SIZE: int = _get_nested(_CONFIG, "chunking", "parent_child", "parent_size", default=1200)
CHILD_CHUNK_SIZE: int = _get_nested(_CONFIG, "chunking", "parent_child", "child_size", default=250)
CHILD_OVERLAP: int = _get_nested(_CONFIG, "chunking", "parent_child", "child_overlap", default=50)

# Late chunking
LATE_CHUNK_BASE_SIZE: int = _get_nested(_CONFIG, "chunking", "late", "base_size", default=1000)
LATE_CHUNK_SPLIT_SIZE: int = _get_nested(_CONFIG, "chunking", "late", "split_size", default=300)
LATE_CHUNK_CONTEXT_WINDOW: int = _get_nested(_CONFIG, "chunking", "late", "context_window", default=150)

# ============================================================================
# Retrieval Configuration
# ============================================================================

TOP_K_RESULTS: int = _get_nested(_CONFIG, "retrieval", "top_k", default=4)
SIMILARITY_THRESHOLD: float = _get_nested(_CONFIG, "retrieval", "similarity_threshold", default=0.7)

# Hybrid retrieval
HYBRID_BM25_TOP_K: int = _get_nested(_CONFIG, "retrieval", "hybrid", "bm25_top_k", default=10)
HYBRID_DENSE_TOP_K: int = _get_nested(_CONFIG, "retrieval", "hybrid", "dense_top_k", default=10)
HYBRID_RRF_K: int = _get_nested(_CONFIG, "retrieval", "hybrid", "rrf_k", default=60)
HYBRID_ENSEMBLE_WEIGHTS: list = _get_nested(
    _CONFIG, "retrieval", "hybrid", "ensemble_weights", default=[0.5, 0.5]
)
HYBRID_RERANKER_MODEL: str = _get_nested(
    _CONFIG, "retrieval", "hybrid", "reranker_model",
    default="BAAI/bge-reranker-v2-m3",
)
HYBRID_RERANKER_TOP_N: int = _get_nested(
    _CONFIG, "retrieval", "hybrid", "reranker_top_n", default=4
)

# ============================================================================
# Qdrant Configuration
# ============================================================================

QDRANT_MODE: str = _get_nested(_CONFIG, "qdrant", "mode", default="local")  # "local" | "server"
QDRANT_URL: str = _get_nested(_CONFIG, "qdrant", "url", default="http://localhost:6333")
QDRANT_API_KEY: Optional[str] = os.getenv("QDRANT_API_KEY")  # None = local instance
QDRANT_VECTOR_SIZE: int = _get_nested(_CONFIG, "qdrant", "vector_size", default=1024)
QDRANT_DISTANCE: str = _get_nested(_CONFIG, "qdrant", "distance", default="cosine")

# One collection per chunking strategy
QDRANT_COLLECTIONS: Dict[str, str] = _get_nested(
    _CONFIG, "qdrant", "collections",
    default={
        "semantic": "primelands_semantic",
        "fixed": "primelands_fixed",
        "sliding": "primelands_sliding",
        "parent_child": "primelands_parent_child",
        "late": "primelands_late",
    },
)

# ============================================================================
# CAG Configuration
# ============================================================================

CAG_CACHE_TTL: int = _get_nested(_CONFIG, "cag", "cache_ttl", default=86400)
CAG_CACHE_MAX_SIZE: int = _get_nested(_CONFIG, "cag", "max_cache_size", default=1000)
CAG_SIMILARITY_THRESHOLD: float = _get_nested(_CONFIG, "cag", "similarity_threshold", default=0.90)
CAG_HISTORY_TTL_HOURS: int = _get_nested(_CONFIG, "cag", "history_ttl_hours", default=24)

# ============================================================================
# FAQ Loading
# ============================================================================

def load_faqs() -> list:
    """Load FAQ questions from config/faqs.yaml, flattened across all categories.

    Returns:
        List of FAQ question strings used to pre-warm the CAG semantic cache.
    """
    faqs_config = _load_yaml("faqs.yaml")
    all_faqs: list = []
    for questions in faqs_config.values():
        if isinstance(questions, list):
            all_faqs.extend(questions)
    return all_faqs


KNOWN_FAQS: list = load_faqs()

# ============================================================================
# CRAG Configuration
# ============================================================================

CRAG_CONFIDENCE_THRESHOLD: float = _get_nested(_CONFIG, "crag", "confidence_threshold", default=0.6)
CRAG_EXPANDED_K: int = _get_nested(_CONFIG, "crag", "expanded_k", default=8)

# ============================================================================
# Crawling Configuration
# ============================================================================

CRAWL_BASE_URL: str = _get_nested(
    _CONFIG, "crawling", "base_url", default="https://www.primelands.lk"
)
CRAWL_MAX_DEPTH: int = _get_nested(_CONFIG, "crawling", "max_depth", default=3)
CRAWL_DELAY_SECONDS: float = _get_nested(_CONFIG, "crawling", "delay_seconds", default=2.0)
CRAWL_MAX_PAGES: int = _get_nested(_CONFIG, "crawling", "max_pages", default=5000)
CRAWL_EXCLUDE_PATTERNS: list = _get_nested(
    _CONFIG, "crawling", "exclude_patterns", default=[
        "/login", "/terms", "/privacy", "/admin",
        "/images/", "/downloads/", "/media/",
        "/wp-admin", "/wp-content/uploads",
    ]
)
CRAWL_PROPERTY_FIELDS: list = _get_nested(
    _CONFIG, "crawling", "property_fields", default=[
        "property_id", "title", "address", "price",
        "bedrooms", "bathrooms", "sqft", "amenities", "agent"
    ]
)

# ============================================================================
# Evaluation Output Paths
# ============================================================================

CHUNKING_COMPARISON_FILE = _PROJECT_ROOT / _get_nested(
    _CONFIG, "evaluation", "chunking_comparison_file",
    default="data/results/chunking_comparison.csv",
)
CAG_STATS_FILE = _PROJECT_ROOT / _get_nested(
    _CONFIG, "evaluation", "cag_stats_file",
    default="data/results/cag_stats.json",
)
CRAG_IMPACT_FILE = _PROJECT_ROOT / _get_nested(
    _CONFIG, "evaluation", "crag_impact_file",
    default="data/results/crag_impact.csv",
)

# ============================================================================
# API Key Helper
# ============================================================================

def get_api_key(provider: Optional[str] = None) -> Optional[str]:
    """Return the API key for the given provider from environment variables.

    Args:
        provider: Provider key. Defaults to :data:`PROVIDER`.

    Returns:
        API key string, or ``None`` if the environment variable is unset.
    """
    p = provider or PROVIDER
    key_map: Dict[str, str] = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "groq": "GROQ_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
    }
    env_var = key_map.get(p, f"{p.upper()}_API_KEY")
    return os.getenv(env_var)


# ============================================================================
# Validate & Dump Helpers
# ============================================================================

def validate() -> None:
    """Validate configuration and create required directories.

    Raises:
        ValueError: If the active provider has no API key set.
        OSError: If a required directory cannot be created.
    """
    api_key = get_api_key()
    if not api_key:
        key_name = "OPENROUTER_API_KEY" if PROVIDER == "openrouter" else f"{PROVIDER.upper()}_API_KEY"
        raise ValueError(
            f"Missing required secret: {key_name}. "
            f"Add it to your .env file."
        )

    required_dirs = [DATA_DIR, VECTOR_DIR, MARKDOWN_DIR, CACHE_DIR, RESULTS_DIR]
    for dir_path in required_dirs:
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as e:
            raise OSError(f"Cannot create directory {dir_path}: {e}") from e


def dump() -> None:
    """Print all active non-secret configuration values for debugging."""
    print("\n" + "=" * 60)
    print("PRIME LANDS — ACTIVE CONFIGURATION (non-secret)")
    print("=" * 60)

    print("\nProvider:")
    print(f"   Provider    : {PROVIDER}")
    print(f"   Model Tier  : {MODEL_TIER}")
    print(f"   Chat Model  : {CHAT_MODEL}")
    print(f"   Embed Model : {EMBEDDING_MODEL}")
    print(f"   Embed Prov  : {EMBEDDING_PROVIDER}")
    print(f"   Embed Device: {EMBEDDING_DEVICE}")

    print("\nDirectories:")
    print(f"   Data Root   : {DATA_DIR}")
    print(f"   Vector Store: {VECTOR_DIR}")
    print(f"   Markdown    : {MARKDOWN_DIR}")
    print(f"   Cache       : {CACHE_DIR}")
    print(f"   Results     : {RESULTS_DIR}")

    print("\nQdrant:")
    print(f"   URL         : {QDRANT_URL}")
    print(f"   Vector Size : {QDRANT_VECTOR_SIZE}")
    print(f"   Distance    : {QDRANT_DISTANCE}")
    for strategy, col in QDRANT_COLLECTIONS.items():
        print(f"   Collection  : [{strategy}] {col}")

    print("\nChunking:")
    print(f"   Fixed         : {FIXED_CHUNK_SIZE} tok / {FIXED_CHUNK_OVERLAP} overlap")
    print(f"   Sliding       : {SLIDING_WINDOW_SIZE} window / {SLIDING_STRIDE_SIZE} stride")
    print(f"   Parent-Child  : {PARENT_CHUNK_SIZE} → {CHILD_CHUNK_SIZE} tok")
    print(f"   Late Chunk    : {LATE_CHUNK_BASE_SIZE} → {LATE_CHUNK_SPLIT_SIZE} tok")

    print("\nRetrieval:")
    print(f"   Top-K       : {TOP_K_RESULTS}")
    print(f"   Threshold   : {SIMILARITY_THRESHOLD}")

    print("\nCAG:")
    print(f"   TTL         : {CAG_CACHE_TTL}s")
    print(f"   Max Size    : {CAG_CACHE_MAX_SIZE}")
    print(f"   Similarity  : {CAG_SIMILARITY_THRESHOLD}")

    print("\nCRAG:")
    print(f"   Confidence  : {CRAG_CONFIDENCE_THRESHOLD}")
    print(f"   Expanded K  : {CRAG_EXPANDED_K}")

    print("\nCrawling:")
    print(f"   Base URL    : {CRAWL_BASE_URL}")
    print(f"   Max Depth   : {CRAWL_MAX_DEPTH}")
    print(f"   Max Pages   : {CRAWL_MAX_PAGES}")

    print("\n" + "=" * 60 + "\n")


# ============================================================================
# Model Catalogue Helpers
# ============================================================================

def get_all_models() -> Dict[str, Any]:
    """Return the full models.yaml dictionary."""
    return _MODELS


def get_config() -> Dict[str, Any]:
    """Return the full config.yaml dictionary."""
    return _CONFIG


__all__ = [
    # Paths
    "DATA_DIR", "CRAWL_OUT_DIR", "VECTOR_DIR", "MARKDOWN_DIR", "CACHE_DIR",
    "CORPUS_FILE", "RESULTS_DIR",
    # LLM
    "PROVIDER", "MODEL_TIER", "OPENROUTER_BASE_URL",
    "CHAT_MODEL", "EMBEDDING_MODEL", "OPENAI_CHAT_MODEL",
    "LLM_TEMPERATURE", "LLM_MAX_TOKENS", "LLM_STREAMING",
    "EMBEDDING_PROVIDER", "EMBEDDING_BATCH_SIZE", "EMBEDDING_SHOW_PROGRESS",
    "EMBEDDING_DEVICE", "EMBEDDING_NORMALIZE",
    # Qdrant
    "QDRANT_MODE", "QDRANT_URL", "QDRANT_API_KEY", "QDRANT_VECTOR_SIZE",
    "QDRANT_DISTANCE", "QDRANT_COLLECTIONS",
    # Chunking
    "FIXED_CHUNK_SIZE", "FIXED_CHUNK_OVERLAP",
    "SEMANTIC_MAX_CHUNK_SIZE", "SEMANTIC_MIN_CHUNK_SIZE",
    "SLIDING_WINDOW_SIZE", "SLIDING_STRIDE_SIZE",
    "PARENT_CHUNK_SIZE", "CHILD_CHUNK_SIZE", "CHILD_OVERLAP",
    "LATE_CHUNK_BASE_SIZE", "LATE_CHUNK_SPLIT_SIZE", "LATE_CHUNK_CONTEXT_WINDOW",
    # Retrieval
    "TOP_K_RESULTS", "SIMILARITY_THRESHOLD",
    "HYBRID_BM25_TOP_K", "HYBRID_DENSE_TOP_K", "HYBRID_RRF_K",
    "HYBRID_ENSEMBLE_WEIGHTS", "HYBRID_RERANKER_MODEL", "HYBRID_RERANKER_TOP_N",
    # CAG
    "CAG_CACHE_TTL", "CAG_CACHE_MAX_SIZE",
    "CAG_SIMILARITY_THRESHOLD", "CAG_HISTORY_TTL_HOURS",
    "KNOWN_FAQS",
    # CRAG
    "CRAG_CONFIDENCE_THRESHOLD", "CRAG_EXPANDED_K",
    # Crawling
    "CRAWL_BASE_URL", "CRAWL_MAX_DEPTH", "CRAWL_DELAY_SECONDS", "CRAWL_MAX_PAGES",
    "CRAWL_EXCLUDE_PATTERNS", "CRAWL_PROPERTY_FIELDS",
    # Evaluation
    "CHUNKING_COMPARISON_FILE", "CAG_STATS_FILE", "CRAG_IMPACT_FILE",
    # Helpers
    "get_api_key", "get_chat_model", "get_embedding_model",
    "get_all_models", "get_config", "load_faqs",
    "validate", "dump",
]
