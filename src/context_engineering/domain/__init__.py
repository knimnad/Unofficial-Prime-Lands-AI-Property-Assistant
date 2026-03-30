"""
Domain layer — core business logic for Prime Lands Real Estate Intelligence Platform.

Contains:
- models: Domain data models (Document, Chunk, Evidence, RAGQuery, RAGResponse)
- utils: Helper functions (format_docs, confidence scoring, citations)
- prompts: RAG prompt templates for property Q&A
"""

from .models import Document, Chunk, Evidence, RAGQuery, RAGResponse
from .utils import format_docs, calculate_confidence, extract_citations, truncate_text

__all__ = [
    # Models
    "Document",
    "Chunk",
    "Evidence",
    "RAGQuery",
    "RAGResponse",
    # Utils
    "format_docs",
    "calculate_confidence",
    "extract_citations",
    "truncate_text",
]
