"""
Embedding model factory for the Prime Lands Real Estate Intelligence Platform.

Default: Qwen/Qwen3-Embedding-0.6B running locally via sentence-transformers
(1024 dims, matches Qdrant vector_size, no API key required).

Also supports API-based providers (OpenRouter, OpenAI, Groq) for environments
where local inference is unavailable.

All settings are driven by config.yaml — set ``embedding.provider`` to switch:
  huggingface → local sentence-transformers (default)
  openrouter  → OpenAI-compatible unified API
  openai      → direct OpenAI endpoint
  groq        → Groq embedding endpoint

Usage:
    from context_engineering.infrastructure.llm_providers import get_default_embeddings

    embedder = get_default_embeddings()                      # Qwen3 local (default)
    embedder = get_default_embeddings(tier="small")          # bge-small local
    embedder = get_default_embeddings(provider="openai")     # text-embedding-3-large
    embedder = get_default_embeddings(device="cuda")         # local on GPU
"""

import logging
import os
from typing import Any, Optional, Union

from context_engineering.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
    EMBEDDING_PROVIDER,
    EMBEDDING_SHOW_PROGRESS,
    OPENROUTER_BASE_URL,
    PROVIDER,
    get_api_key,
    get_embedding_model,
)

logger = logging.getLogger(__name__)


def _strip_provider_prefix(model: str) -> str:
    """Strip provider prefix from a model name if present.

    OpenRouter model names use ``provider/model`` format, but the underlying
    OpenAI SDK expects bare model names.

    Args:
        model: Model name, potentially with a provider prefix.

    Returns:
        Bare model name without the prefix.

    Examples:
        >>> _strip_provider_prefix("openai/text-embedding-3-large")
        'text-embedding-3-large'
        >>> _strip_provider_prefix("BAAI/bge-m3")
        'BAAI/bge-m3'
    """
    # Only strip if it looks like a provider prefix (lowercase/known providers)
    known_prefixes = ("openai/",)
    for prefix in known_prefixes:
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _build_hf_embeddings(
    model: str,
    device: str,
    normalize: bool,
    show_progress: bool,
    **kwargs: Any,
):
    """Instantiate a local HuggingFace embedding model via sentence-transformers.

    Args:
        model: HuggingFace model ID (e.g. ``"Qwen/Qwen3-Embedding-0.6B"``).
        device: Torch device string (``"cpu"``, ``"cuda"``, ``"mps"``).
        normalize: L2-normalise output vectors (required for cosine similarity).
        show_progress: Show tqdm progress bar.
        **kwargs: Forwarded to ``HuggingFaceEmbeddings``.

    Returns:
        A ``HuggingFaceEmbeddings`` instance.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings  # lazy import
    except ImportError as exc:
        raise ImportError(
            "langchain-huggingface and sentence-transformers are required for "
            "local embeddings. Run: pip install langchain-huggingface sentence-transformers"
        ) from exc

    logger.info("Loading local embedding model '%s' on device='%s'", model, device)
    return HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize},
        show_progress=show_progress,
        **kwargs,
    )


def get_default_embeddings(
    model: Optional[str] = None,
    provider: Optional[str] = None,
    tier: str = "default",
    batch_size: Optional[int] = None,
    show_progress: Optional[bool] = None,
    device: Optional[str] = None,
    normalize: Optional[bool] = None,
    **kwargs: Any,
):
    """Create and return an embedding model instance.

    Chooses the backend based on ``embedding.provider`` in config.yaml:

    * ``"huggingface"`` (default) — Qwen/Qwen3-Embedding-0.6B running locally
      via sentence-transformers. No API key needed. Requires
      ``langchain-huggingface`` and ``sentence-transformers``.
    * ``"openrouter"`` — OpenAI-compatible API routed through OpenRouter.
    * ``"openai"`` / ``"groq"`` / others — direct provider API access.

    Args:
        model: Explicit model name. Overrides provider + tier resolution.
        provider: Embedding provider key. Defaults to
            ``config.EMBEDDING_PROVIDER`` (not ``config.PROVIDER``).
        tier: Embedding tier (``"default"`` or ``"small"``).
            Ignored when ``model`` is given.
        batch_size: Texts per API call (API providers only).
            Defaults to ``config.EMBEDDING_BATCH_SIZE``.
        show_progress: Show tqdm progress bar.
            Defaults to ``config.EMBEDDING_SHOW_PROGRESS``.
        device: Torch device for local inference (``"cpu"``, ``"cuda"``, ``"mps"``).
            Defaults to ``config.EMBEDDING_DEVICE``. Ignored for API providers.
        normalize: L2-normalise vectors before storing (local inference only).
            Defaults to ``config.EMBEDDING_NORMALIZE``.
        **kwargs: Additional keyword arguments forwarded to the underlying
            LangChain embeddings class.

    Returns:
        A LangChain-compatible embeddings instance
        (``HuggingFaceEmbeddings`` or ``OpenAIEmbeddings``).

    Raises:
        ValueError: If no API key can be resolved for an API-based provider.
        ImportError: If ``langchain-huggingface`` is missing for local inference.
    """
    # EMBEDDING_PROVIDER is separate from PROVIDER (the chat provider)
    use_provider = provider or EMBEDDING_PROVIDER
    use_model = model or get_embedding_model(provider=use_provider, tier=tier)
    use_show_progress = show_progress if show_progress is not None else EMBEDDING_SHOW_PROGRESS

    logger.debug(
        "Creating embeddings | provider=%s model=%s", use_provider, use_model
    )

    try:
        # ── Local HuggingFace (default) ──────────────────────────────────────
        if use_provider == "huggingface":
            use_device = device or EMBEDDING_DEVICE
            use_normalize = normalize if normalize is not None else EMBEDDING_NORMALIZE
            return _build_hf_embeddings(
                model=use_model,
                device=use_device,
                normalize=use_normalize,
                show_progress=use_show_progress,
                **kwargs,
            )

        # ── API-based providers ──────────────────────────────────────────────
        use_model_bare = _strip_provider_prefix(use_model)
        use_batch_size = batch_size if batch_size is not None else EMBEDDING_BATCH_SIZE

        api_key = get_api_key(use_provider)
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")  # backward-compat fallback
        if not api_key:
            raise ValueError(
                f"No API key found for embedding provider '{use_provider}'. "
                f"Set the corresponding key in your .env file."
            )

        if use_provider == "openrouter":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=use_model_bare,
                openai_api_key=api_key,
                openai_api_base=OPENROUTER_BASE_URL,
                chunk_size=use_batch_size,
                show_progress_bar=use_show_progress,
                **kwargs,
            )
        else:
            # Direct provider (OpenAI, Groq, etc.)
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=use_model_bare,
                openai_api_key=api_key,
                chunk_size=use_batch_size,
                show_progress_bar=use_show_progress,
                **kwargs,
            )

    except (ValueError, ImportError):
        raise
    except Exception as e:
        logger.error(
            "Failed to create embeddings (provider=%s, model=%s): %s",
            use_provider, use_model, e, exc_info=True,
        )
        raise


def get_small_embeddings(**kwargs: Any):
    """Return the small-tier local embedding model (BAAI/bge-small-en-v1.5, 384 dims).

    Args:
        **kwargs: Forwarded to :func:`get_default_embeddings`.

    Returns:
        A LangChain-compatible embeddings instance.
    """
    return get_default_embeddings(tier="small", **kwargs)


__all__ = [
    "get_default_embeddings",
    "get_small_embeddings",
]
