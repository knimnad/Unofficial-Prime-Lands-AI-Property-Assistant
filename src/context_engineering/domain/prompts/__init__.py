"""
Prompt templates for the Prime Lands Real Estate Intelligence Platform.

Contains:
- rag_templates: RAG prompt templates and builder helpers for property Q&A
"""

from .rag_templates import (
    RAG_TEMPLATE,
    SYSTEM_HEADER,
    EVIDENCE_SLOT,
    USER_SLOT,
    ASSISTANT_GUIDANCE,
    build_rag_prompt,
    build_system_message,
)

__all__ = [
    "RAG_TEMPLATE",
    "SYSTEM_HEADER",
    "EVIDENCE_SLOT",
    "USER_SLOT",
    "ASSISTANT_GUIDANCE",
    "build_rag_prompt",
    "build_system_message",
]
