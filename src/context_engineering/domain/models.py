"""
Core domain models for the Prime Lands Real Estate Intelligence Platform.

Defines Document, Chunk, Evidence, and related data structures
for property listings, project pages, and RAG responses.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


@dataclass
class Document:
    """Represents a crawled web document from primelands.lk.

    Attributes:
        url: Source URL of the document.
        title: Document or page title.
        content: Full text content (Markdown).
        metadata: Additional metadata (property_type, price, bedrooms,
            location, project_name, headings, links, depth, etc.)
    """
    url: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.url:
            raise ValueError("Document URL cannot be empty")
        if not self.content:
            raise ValueError("Document content cannot be empty")


@dataclass
class Chunk:
    """Represents a text chunk from a property document.

    Attributes:
        text: The chunk content.
        strategy: Chunking strategy used
            (semantic / fixed / sliding / parent_child / late).
        chunk_index: Position in the original document.
        url: Source document URL.
        title: Source document title.
        metadata: Additional metadata (property fields, parent_id, etc.)
    """
    text: str
    strategy: str
    chunk_index: int
    url: str
    title: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        valid = {"semantic", "fixed", "sliding", "parent_child", "late"}
        if self.strategy not in valid:
            raise ValueError(
                f"Invalid strategy: {self.strategy}. Must be one of {valid}"
            )


@dataclass
class Evidence:
    """Represents retrieved evidence for RAG.

    Attributes:
        url: Source URL from primelands.lk.
        title: Source page title.
        quote: Text excerpt (first ~400 chars).
        strategy: Chunking strategy that produced this chunk.
        score: Similarity / relevance score (optional).
        metadata: Additional metadata (property_type, price, location, etc.)
    """
    url: str
    title: str
    quote: str
    strategy: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGQuery:
    """Represents a RAG query with context.

    Attributes:
        query: User question about properties.
        k: Number of documents to retrieve.
        confidence_threshold: Minimum confidence for CRAG.
        use_cache: Whether to check CAG cache first.
    """
    query: str
    k: int = 4
    confidence_threshold: float = 0.6
    use_cache: bool = True


@dataclass
class RAGResponse:
    """Represents a RAG response with metadata.

    Attributes:
        answer: Generated answer text.
        evidence: List of Evidence objects with source citations.
        confidence: Confidence score (for CRAG).
        cache_hit: Whether answer came from cache (for CAG).
        generation_time: Time taken to generate (seconds).
        metadata: Additional metadata (correction_applied, retrieval_method, etc.)
    """
    answer: str
    evidence: List[Evidence]
    confidence: Optional[float] = None
    cache_hit: bool = False
    generation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = [
    "Document",
    "Chunk",
    "Evidence",
    "RAGQuery",
    "RAGResponse",
]
