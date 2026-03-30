"""
Helper functions for the RAG pipeline.

Includes document formatting, confidence scoring, and citation utilities.
All functions are pure — no external dependencies, no I/O, no state.
"""

import re
from typing import List


def format_docs(docs: list) -> str:
    """Format list of Documents into a single context string.

    Used inside the LCEL chain as the second step after the retriever::

        retriever | format_docs   # docs → context string

    Args:
        docs: List of LangChain Document objects.

    Returns:
        Formatted context string with source URLs and property metadata.
    """
    formatted = []
    for i, doc in enumerate(docs, 1):
        url = doc.metadata.get("source_url") or doc.metadata.get("url", "N/A")
        title = doc.metadata.get("title", "N/A")
        content = doc.page_content[:500]
        formatted.append(
            f"[Source {i}: {url}]\n"
            f"Title: {title}\n"
            f"Content: {content}\n"
        )
    return "\n---\n".join(formatted)


def calculate_confidence(docs: list, query: str) -> float:
    """Calculate confidence score for retrieved documents.

    Multi-factor heuristic:
    1. Keyword overlap (query words found in docs)
    2. Content richness (average doc length)
    3. Strategy diversity (chunks from different strategies)

    Used by CRAG to decide whether to accept, refine, or reject retrieval.

    Args:
        docs: List of retrieved LangChain Document objects.
        query: User query string.

    Returns:
        Confidence score between 0.0 and 1.0.
    """
    if not docs:
        return 0.0

    query_words = set(query.lower().split())

    # Factor 1: Keyword overlap
    overlaps = []
    for doc in docs:
        doc_words = set(doc.page_content.lower().split())
        overlap = len(query_words & doc_words) / len(query_words) if query_words else 0
        overlaps.append(overlap)
    keyword_score = sum(overlaps) / len(overlaps)

    # Factor 2: Content richness
    avg_length = sum(len(doc.page_content) for doc in docs) / len(docs)
    length_score = min(avg_length / 500, 1.0)

    # Factor 3: Strategy diversity (5 strategies in Prime Lands)
    strategies = {doc.metadata.get("strategy", "unknown") for doc in docs}
    diversity_score = min(len(strategies) / 5.0, 1.0)

    # Weighted average
    confidence = (
        0.5 * keyword_score
        + 0.3 * length_score
        + 0.2 * diversity_score
    )

    return confidence


def extract_citations(text: str) -> List[str]:
    """Extract [url] citations from generated text.

    Args:
        text: Generated answer with inline citations.

    Returns:
        List of cited URLs (deduplicated, order preserved).
    """
    citations = re.findall(r"\[([^\]]+)\]", text)
    urls = [c for c in citations if "http" in c or ".lk" in c or ".com" in c]
    return list(dict.fromkeys(urls))


def truncate_text(text: str, max_length: int = 400) -> str:
    """Truncate text to maximum length for quotes/previews.

    Cuts at the last space before ``max_length`` to avoid breaking words.

    Args:
        text: Text to truncate.
        max_length: Maximum character length.

    Returns:
        Truncated text with ellipsis if truncated.
    """
    if len(text) <= max_length:
        return text

    return text[:max_length].rsplit(" ", 1)[0] + "..."


__all__ = [
    "format_docs",
    "calculate_confidence",
    "extract_citations",
    "truncate_text",
]
