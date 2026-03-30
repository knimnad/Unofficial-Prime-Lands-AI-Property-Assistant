"""
LLM providers — factory functions for the Prime Lands RAG system.

Supports multiple providers via OpenRouter unified API:
- OpenAI (GPT-4o, GPT-4o-mini, o3-mini)
- Anthropic (Claude 3.5 Sonnet, Claude 3 Haiku)
- Google (Gemini 2.0 Flash)
- Groq (Llama 3.1 8B / 70B, DeepSeek R1)
- DeepSeek (deepseek-chat, deepseek-reasoner)

All provider/model selection is driven by config.yaml — no hardcoded values.

Usage:
    from context_engineering.infrastructure.llm_providers import get_chat_llm, get_default_embeddings

    # Default model from config.yaml
    llm = get_chat_llm()

    # Specific model via OpenRouter
    llm = get_chat_llm(model="anthropic/claude-3-5-sonnet")

    # By tier
    llm = get_chat_llm(tier="reason")

    # Embeddings
    embedder = get_default_embeddings()
"""

from .llm_services import (
    get_chat_llm,
    get_reasoning_llm,
    get_strong_llm,
    list_available_models,
)
from .embeddings import (
    get_default_embeddings,
    get_small_embeddings,
)

__all__ = [
    # Chat LLMs
    "get_chat_llm",
    "get_reasoning_llm",
    "get_strong_llm",
    "list_available_models",
    # Embeddings
    "get_default_embeddings",
    "get_small_embeddings",
]
