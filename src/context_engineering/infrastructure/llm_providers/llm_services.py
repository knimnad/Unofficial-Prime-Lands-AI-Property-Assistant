"""
LLM factory functions for the Prime Lands Real Estate Intelligence Platform.

Provides a unified factory interface over multiple providers via OpenRouter,
or direct provider access for OpenAI-compatible providers.

All provider/model/key selection is driven by config.yaml and .env.
"""

import logging
import os
from typing import TYPE_CHECKING, Any, Optional

from context_engineering.config import (
    CHAT_MODEL,
    LLM_MAX_TOKENS,
    LLM_STREAMING,
    LLM_TEMPERATURE,
    OPENROUTER_BASE_URL,
    PROVIDER,
    get_api_key,
    get_chat_model,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI

# OpenRouter headers identify the project (required by OpenRouter ToS)
_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/prime-lands/real-estate-rag",
    "X-Title": "Prime Lands Real Estate Intelligence Platform",
}

# Providers exposing OpenAI-compatible chat-completions APIs.
_OPENAI_COMPAT_BASE_URLS = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai/",
}

# Backward-compatible replacements for recently retired model IDs.
_MODEL_REPLACEMENTS = {
    "llama-3.1-70b-versatile": "llama-3.3-70b-versatile",
    "deepseek-r1-distill-llama-70b": "openai/gpt-oss-120b",
}


def get_chat_llm(
    model: Optional[str] = None,
    provider: Optional[str] = None,
    tier: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: Optional[bool] = None,
    **kwargs: Any,
) -> "ChatOpenAI":
    """Create and return a chat LLM instance.

    Resolution order:
    1) explicit args, 2) tier->model from models.yaml, 3) module defaults.
    """
    use_provider = provider or PROVIDER

    # Model resolution
    if model:
        use_model = model
    elif tier:
        use_model = get_chat_model(provider=use_provider, tier=tier)
    else:
        use_model = CHAT_MODEL

    if use_provider == "groq" and use_model in _MODEL_REPLACEMENTS:
        replacement = _MODEL_REPLACEMENTS[use_model]
        logger.warning(
            "Model '%s' is retired for provider '%s'; using '%s' instead.",
            use_model,
            use_provider,
            replacement,
        )
        use_model = replacement

    # API key resolution with clear error message
    api_key = get_api_key(use_provider)
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")  # backward-compat fallback
    if not api_key:
        raise ValueError(
            f"No API key found for provider '{use_provider}'. "
            "Set the corresponding key in your .env file "
            "(e.g. GROQ_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY)."
        )

    use_temperature = temperature if temperature is not None else LLM_TEMPERATURE
    use_max_tokens = max_tokens if max_tokens is not None else LLM_MAX_TOKENS
    use_streaming = streaming if streaming is not None else LLM_STREAMING

    logger.debug(
        "Creating ChatLLM | provider=%s model=%s temperature=%s",
        use_provider,
        use_model,
        use_temperature,
    )

    try:
        from langchain_openai import ChatOpenAI

        if use_provider == "openrouter":
            return ChatOpenAI(
                model=use_model,
                temperature=use_temperature,
                max_tokens=use_max_tokens,
                streaming=use_streaming,
                openai_api_key=api_key,
                openai_api_base=OPENROUTER_BASE_URL,
                default_headers=_OPENROUTER_HEADERS,
                **kwargs,
            )

        if use_provider not in _OPENAI_COMPAT_BASE_URLS:
            raise ValueError(
                f"Provider '{use_provider}' is not configured for direct ChatOpenAI usage. "
                "Use provider='openrouter' or add a base URL mapping."
            )

        # Direct provider access via OpenAI-compatible interface
        llm_kwargs = {
            "model": use_model,
            "temperature": use_temperature,
            "max_tokens": use_max_tokens,
            "streaming": use_streaming,
            "openai_api_key": api_key,
        }
        base_url = _OPENAI_COMPAT_BASE_URLS[use_provider]
        if base_url:
            llm_kwargs["openai_api_base"] = base_url
        llm_kwargs.update(kwargs)

        return ChatOpenAI(**llm_kwargs)

    except Exception as e:
        logger.error(
            "Failed to create ChatLLM (provider=%s, model=%s): %s",
            use_provider,
            use_model,
            e,
            exc_info=True,
        )
        raise


def get_reasoning_llm(**kwargs: Any) -> "ChatOpenAI":
    """Return a reasoning-optimized LLM."""
    return get_chat_llm(tier="reason", **kwargs)


def get_strong_llm(**kwargs: Any) -> "ChatOpenAI":
    """Return a high-capability LLM."""
    return get_chat_llm(tier="strong", **kwargs)


def list_available_models() -> dict:
    """Return all model definitions from models.yaml."""
    from context_engineering.config import get_all_models  # avoid circular import

    return get_all_models()


__all__ = [
    "get_chat_llm",
    "get_reasoning_llm",
    "get_strong_llm",
    "list_available_models",
]
