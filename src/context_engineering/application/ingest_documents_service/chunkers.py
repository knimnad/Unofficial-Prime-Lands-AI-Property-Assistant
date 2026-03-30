"""
Text chunking strategies for the Prime Lands Real Estate Intelligence Platform.

Provides 5 chunking strategies:
1. Semantic/Heading-Aware  — Split by document structure (markdown headings)
2. Fixed-Window            — Uniform chunks with overlap
3. Sliding-Window          — Overlapping windows for better recall
4. Parent-Child (Two-Tier) — Small children with large parent context
5. Query-Focused Late Chunking — Large base passages, split on retrieval

All strategies are domain-agnostic and work on any crawled documents.
All configuration is read from context_engineering.config (no hardcoded values).
All functions include comprehensive error handling for production resilience.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import tiktoken
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from context_engineering.config import (
    CHILD_CHUNK_SIZE,
    CHILD_OVERLAP,
    FIXED_CHUNK_OVERLAP,
    FIXED_CHUNK_SIZE,
    LATE_CHUNK_BASE_SIZE,
    LATE_CHUNK_CONTEXT_WINDOW,
    LATE_CHUNK_SPLIT_SIZE,
    PARENT_CHUNK_SIZE,
    SEMANTIC_MAX_CHUNK_SIZE,
    SEMANTIC_MIN_CHUNK_SIZE,
    SLIDING_STRIDE_SIZE,
    SLIDING_WINDOW_SIZE,
)
from context_engineering.domain.models import Chunk, Document

logger = logging.getLogger(__name__)


# ============================================================================
# Utility Functions
# ============================================================================

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens in text using tiktoken.

    Args:
        text: Input text to count tokens for.
        model: Tiktoken model name for encoding selection.

    Returns:
        Integer token count. Returns character-based estimate on failure.
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.warning("tiktoken encoding unavailable, using char estimate: %s", e)
            return len(text) // 4
    return len(encoding.encode(text))


def _validate_document(doc: Dict[str, Any]) -> bool:
    """Validate a document dict has required fields with non-empty content.

    Args:
        doc: Document dictionary to validate.

    Returns:
        True if valid, False otherwise.
    """
    if not isinstance(doc, dict):
        logger.warning("Skipping non-dict document: %s", type(doc))
        return False
    if not doc.get("content", "").strip():
        logger.debug("Skipping document with empty content: %s", doc.get("url", "unknown"))
        return False
    if not doc.get("url", "").strip():
        logger.debug("Skipping document with empty URL")
        return False
    return True


# ============================================================================
# 1. SEMANTIC / HEADING-AWARE CHUNKING
# ============================================================================

def semantic_chunk(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split documents by markdown heading structure.

    Preserves topic coherence by splitting on h1/h2/h3 boundaries.
    Sections exceeding SEMANTIC_MAX_CHUNK_SIZE are further split with
    RecursiveCharacterTextSplitter. Sections shorter than
    SEMANTIC_MIN_CHUNK_SIZE are skipped.

    Use when: Documents have clear heading hierarchy (crawled HTML pages).
    Pros: Preserves topic coherence.
    Cons: Variable chunk sizes.

    Args:
        documents: List of dicts with 'url', 'title', 'content' keys.
            May also include property metadata fields (property_id, price, etc.).

    Returns:
        List of chunk dicts with keys: url, title, text, strategy,
        chunk_index, heading, and any property metadata passed through.
    """
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0

    headers_to_split = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split,
        strip_headers=False,
    )
    fallback_char_size = SEMANTIC_MAX_CHUNK_SIZE * 4
    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=fallback_char_size,
        chunk_overlap=100,
        length_function=len,
    )

    for doc in documents:
        if not _validate_document(doc):
            continue

        url = doc["url"]
        title = doc.get("title", "")
        content = doc["content"]
        # Pass-through any property metadata (property_id, price, etc.)
        property_meta = {
            k: v for k, v in doc.items()
            if k not in ("url", "title", "content", "links", "depth_level")
        }

        try:
            sections = splitter.split_text(content)
            if not sections:
                sections = [
                    type("_Stub", (), {"page_content": content, "metadata": {}})()
                ]

            for section in sections:
                text = section.page_content.strip()
                if not text or len(text) < SEMANTIC_MIN_CHUNK_SIZE:
                    continue

                heading = (
                    section.metadata.get("h1", "")
                    or section.metadata.get("h2", "")
                    or section.metadata.get("h3", "")
                )

                if count_tokens(text) > SEMANTIC_MAX_CHUNK_SIZE:
                    for sub_text in sub_splitter.split_text(text):
                        if sub_text.strip():
                            chunks.append({
                                "url": url,
                                "title": title,
                                "text": sub_text.strip(),
                                "strategy": "semantic",
                                "chunk_index": chunk_idx,
                                "heading": heading,
                                **property_meta,
                            })
                            chunk_idx += 1
                else:
                    chunks.append({
                        "url": url,
                        "title": title,
                        "text": text,
                        "strategy": "semantic",
                        "chunk_index": chunk_idx,
                        "heading": heading,
                        **property_meta,
                    })
                    chunk_idx += 1

        except Exception as e:
            logger.error("semantic_chunk failed for '%s': %s", url, e, exc_info=True)
            # Graceful fallback — index the full page as a single chunk
            if content.strip():
                chunks.append({
                    "url": url,
                    "title": title,
                    "text": content.strip(),
                    "strategy": "semantic",
                    "chunk_index": chunk_idx,
                    "heading": "",
                    **property_meta,
                })
                chunk_idx += 1

    logger.info("semantic_chunk produced %d chunks from %d documents", chunk_idx, len(documents))
    return chunks


# ============================================================================
# 2. FIXED-WINDOW CHUNKING
# ============================================================================

def fixed_chunk(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split documents into fixed-size chunks with overlap.

    Uses RecursiveCharacterTextSplitter with a character size approximated
    as FIXED_CHUNK_SIZE * 4 chars per token.

    Use when: Need predictable chunk sizes for embedding throughput.
    Pros: Uniform sizes, simple, fast.
    Cons: May break semantic boundaries.

    Args:
        documents: List of dicts with 'url', 'title', 'content' keys.

    Returns:
        List of chunk dicts with keys: url, title, text, strategy,
        chunk_index, token_count, overlap_tokens.
    """
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0

    chunk_size_chars = FIXED_CHUNK_SIZE * 4
    overlap_chars = FIXED_CHUNK_OVERLAP * 4

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=overlap_chars,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for doc in documents:
        if not _validate_document(doc):
            continue

        url = doc["url"]
        title = doc.get("title", "")
        content = doc["content"]
        property_meta = {
            k: v for k, v in doc.items()
            if k not in ("url", "title", "content", "links", "depth_level")
        }

        try:
            doc_chunks = splitter.split_text(content)
            for text in doc_chunks:
                if text.strip():
                    chunks.append({
                        "url": url,
                        "title": title,
                        "text": text.strip(),
                        "strategy": "fixed",
                        "chunk_index": chunk_idx,
                        "token_count": count_tokens(text),
                        "overlap_tokens": FIXED_CHUNK_OVERLAP,
                        **property_meta,
                    })
                    chunk_idx += 1

        except Exception as e:
            logger.error("fixed_chunk failed for '%s': %s", url, e, exc_info=True)

    logger.info("fixed_chunk produced %d chunks from %d documents", chunk_idx, len(documents))
    return chunks


# ============================================================================
# 3. SLIDING-WINDOW CHUNKING
# ============================================================================

def sliding_chunk(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create overlapping sliding windows across document content.

    Moves a fixed-size window forward by stride_chars at each step,
    creating heavily overlapping chunks that maximise recall at the cost
    of a larger index.

    Use when: Need thorough coverage of all content.
    Pros: Better recall, no missed content at chunk boundaries.
    Cons: More chunks (larger index, higher embedding cost).

    Args:
        documents: List of dicts with 'url', 'title', 'content' keys.

    Returns:
        List of chunk dicts with keys: url, title, text, strategy,
        chunk_index, window_index, overlap_tokens.
    """
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0

    window_size_chars = SLIDING_WINDOW_SIZE * 4
    stride_chars = SLIDING_STRIDE_SIZE * 4

    for doc in documents:
        if not _validate_document(doc):
            continue

        url = doc["url"]
        title = doc.get("title", "")
        content = doc["content"]
        content_len = len(content)
        property_meta = {
            k: v for k, v in doc.items()
            if k not in ("url", "title", "content", "links", "depth_level")
        }

        try:
            pos = 0
            window_idx = 0

            while pos < content_len:
                end = min(pos + window_size_chars, content_len)
                window_text = content[pos:end].strip()

                if window_text:
                    chunks.append({
                        "url": url,
                        "title": title,
                        "text": window_text,
                        "strategy": "sliding",
                        "chunk_index": chunk_idx,
                        "window_index": window_idx,
                        "overlap_tokens": SLIDING_STRIDE_SIZE if window_idx > 0 else 0,
                        **property_meta,
                    })
                    chunk_idx += 1
                    window_idx += 1

                pos += stride_chars

        except Exception as e:
            logger.error("sliding_chunk failed for '%s': %s", url, e, exc_info=True)

    logger.info("sliding_chunk produced %d chunks from %d documents", chunk_idx, len(documents))
    return chunks


# ============================================================================
# 4. PARENT-CHILD (TWO-TIER) CHUNKING
# ============================================================================

def parent_child_chunk(
    documents: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Create parent-child chunk pairs for precise retrieval with rich context.

    Algorithm:
        1. Split each document into large *parent* chunks (~PARENT_CHUNK_SIZE tokens).
        2. Within each parent, create small *child* chunks (~CHILD_CHUNK_SIZE tokens).
        3. Index children in Qdrant; children carry a ``parent_id`` back-reference.
        4. At retrieval time: fetch children, look up parent text for LLM context.

    Use when: Want precise vector matches but rich generation context.
    Pros: Best of both worlds — precision + context.
    Cons: More complex retrieval logic; two-pass index construction.

    Args:
        documents: List of dicts with 'url', 'title', 'content' keys.

    Returns:
        Tuple of (child_chunks, parent_chunks).
        Each child dict contains a ``parent_id`` field that links to its parent.
    """
    parent_chunks: List[Dict[str, Any]] = []
    child_chunks: List[Dict[str, Any]] = []
    parent_idx = 0
    child_idx = 0

    parent_size_chars = PARENT_CHUNK_SIZE * 4
    child_size_chars = CHILD_CHUNK_SIZE * 4
    child_overlap_chars = CHILD_OVERLAP * 4

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_size_chars,
        chunk_overlap=200,
        length_function=len,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_size_chars,
        chunk_overlap=child_overlap_chars,
        length_function=len,
    )

    for doc in documents:
        if not _validate_document(doc):
            continue

        url = doc["url"]
        title = doc.get("title", "")
        content = doc["content"]
        property_meta = {
            k: v for k, v in doc.items()
            if k not in ("url", "title", "content", "links", "depth_level")
        }

        try:
            parent_texts = parent_splitter.split_text(content)

            for parent_text in parent_texts:
                if not parent_text.strip():
                    continue

                parent_id = f"{url}::parent::{parent_idx}"

                parent_chunks.append({
                    "parent_id": parent_id,
                    "url": url,
                    "title": title,
                    "text": parent_text.strip(),
                    "strategy": "parent",
                    "chunk_index": parent_idx,
                    "token_count": count_tokens(parent_text),
                    **property_meta,
                })

                child_texts = child_splitter.split_text(parent_text)
                for child_text in child_texts:
                    if child_text.strip():
                        child_chunks.append({
                            "child_id": f"{parent_id}::child::{child_idx}",
                            "parent_id": parent_id,
                            "url": url,
                            "title": title,
                            "text": child_text.strip(),
                            "strategy": "child",
                            "chunk_index": child_idx,
                            "token_count": count_tokens(child_text),
                            **property_meta,
                        })
                        child_idx += 1

                parent_idx += 1

        except Exception as e:
            logger.error("parent_child_chunk failed for '%s': %s", url, e, exc_info=True)

    logger.info(
        "parent_child_chunk produced %d parents, %d children from %d documents",
        parent_idx, child_idx, len(documents),
    )
    return child_chunks, parent_chunks


# ============================================================================
# 5. QUERY-FOCUSED LATE CHUNKING
# ============================================================================

def late_chunk_index(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create large base passages at index time (split to smaller chunks at query time).

    Algorithm:
        1. At INDEX time:  split each document into large base passages
           (~LATE_CHUNK_BASE_SIZE tokens). Mark each as ``splittable=True``.
        2. At QUERY time:  call ``late_chunk_split(passage_text, query)``
           to extract tight, query-relevant sub-passages.

    Use when: Need query-adaptive precision without pre-micro-chunking everything.
    Pros: Compact index, high match density at query time.
    Cons: Requires a two-stage retrieval pipeline.

    Args:
        documents: List of dicts with 'url', 'title', 'content' keys.

    Returns:
        List of base passage chunk dicts with ``splittable=True`` flag.
    """
    chunks: List[Dict[str, Any]] = []
    chunk_idx = 0

    base_size_chars = LATE_CHUNK_BASE_SIZE * 4
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=base_size_chars,
        chunk_overlap=100,
        length_function=len,
    )

    for doc in documents:
        if not _validate_document(doc):
            continue

        url = doc["url"]
        title = doc.get("title", "")
        content = doc["content"]
        property_meta = {
            k: v for k, v in doc.items()
            if k not in ("url", "title", "content", "links", "depth_level")
        }

        try:
            passages = splitter.split_text(content)
            for passage in passages:
                if passage.strip():
                    chunks.append({
                        "url": url,
                        "title": title,
                        "text": passage.strip(),
                        "strategy": "late_chunk_base",
                        "chunk_index": chunk_idx,
                        "token_count": count_tokens(passage),
                        "splittable": True,
                        **property_meta,
                    })
                    chunk_idx += 1

        except Exception as e:
            logger.error("late_chunk_index failed for '%s': %s", url, e, exc_info=True)

    logger.info("late_chunk_index produced %d base passages from %d documents", chunk_idx, len(documents))
    return chunks


def late_chunk_split(passage: str, query: str) -> List[Dict[str, Any]]:
    """Split a base passage near query term matches at retrieval time.

    Called at RETRIEVAL TIME (not index time) to extract tight, relevant
    sub-passages from a previously indexed base passage.

    Args:
        passage: The full base passage text retrieved from Qdrant.
        query: The user's query string used to locate relevant positions.

    Returns:
        Up to 5 deduplicated sub-passage dicts sorted by relevance,
        each with keys: text, match_position, score.
        Returns the whole passage as a single chunk if no query terms match.
    """
    if not passage or not query:
        return [{"text": passage or "", "match_position": 0, "score": 0.0}]

    query_terms = [t for t in query.lower().split() if len(t) > 2]
    passage_lower = passage.lower()

    match_positions: List[int] = []
    for term in query_terms:
        pos = 0
        while True:
            pos = passage_lower.find(term, pos)
            if pos == -1:
                break
            match_positions.append(pos)
            pos += len(term)

    if not match_positions:
        return [{"text": passage, "match_position": 0, "score": 0.0}]

    context_chars = LATE_CHUNK_CONTEXT_WINDOW * 4
    split_size_chars = LATE_CHUNK_SPLIT_SIZE * 4
    chunks: List[Dict[str, Any]] = []

    for match_pos in match_positions:
        start = max(0, match_pos - context_chars)
        end = min(len(passage), match_pos + split_size_chars)
        chunk_text = passage[start:end].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "match_position": match_pos,
                "score": 1.0,
            })

    # Deduplicate by text, keep highest-scored
    seen: set = set()
    unique: List[Dict[str, Any]] = []
    for chunk in sorted(chunks, key=lambda x: x["score"], reverse=True):
        if chunk["text"] not in seen:
            seen.add(chunk["text"])
            unique.append(chunk)

    return unique[:5]


# ============================================================================
# Chunking Service Class
# ============================================================================

class ChunkingService:
    """Unified service for all 5 chunking strategies.

    Wraps each standalone chunking function behind a single interface.
    Supports both synchronous and asynchronous execution so notebooks
    and async pipelines can call it without blocking.

    Usage (sync):
        service = ChunkingService()
        chunks = service.chunk(documents, strategy="semantic")

    Usage (async):
        service = ChunkingService()
        chunks = await service.chunk_async(documents, strategy="fixed")
    """

    def __init__(self) -> None:
        self._strategies: Dict[str, Any] = {
            "semantic": semantic_chunk,
            "fixed": fixed_chunk,
            "sliding": sliding_chunk,
            "parent_child": parent_child_chunk,
            "late_chunk": late_chunk_index,
        }

    def chunk(
        self,
        documents: List[Dict[str, Any]],
        strategy: str = "semantic",
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """Chunk documents using the specified strategy (synchronous).

        Args:
            documents: List of document dicts from the web crawler.
            strategy: One of 'semantic', 'fixed', 'sliding',
                'parent_child', 'late_chunk'.

        Returns:
            List of chunk dicts for most strategies.
            Tuple of (child_chunks, parent_chunks) for 'parent_child'.

        Raises:
            ValueError: If an unknown strategy name is provided.
        """
        if strategy not in self._strategies:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Available: {list(self._strategies.keys())}"
            )
        logger.info("Chunking %d documents with strategy='%s'", len(documents), strategy)
        try:
            return self._strategies[strategy](documents)
        except Exception as e:
            logger.error("ChunkingService.chunk failed (strategy=%s): %s", strategy, e, exc_info=True)
            raise

    async def chunk_async(
        self,
        documents: List[Dict[str, Any]],
        strategy: str = "semantic",
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """Chunk documents asynchronously (non-blocking for async pipelines).

        Runs the CPU-bound chunking function in a thread-pool executor so
        it does not block the event loop.

        Args:
            documents: List of document dicts from the web crawler.
            strategy: Chunking strategy name (same options as ``chunk``).

        Returns:
            Same as ``chunk``.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.chunk, documents, strategy)

    def available_strategies(self) -> List[str]:
        """Return list of available chunking strategy names.

        Returns:
            List of strategy name strings.
        """
        return list(self._strategies.keys())

    def chunk_all_strategies(
        self,
        documents: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run all 5 strategies and return results keyed by strategy name.

        Useful for the Part 4 Performance Arena comparison notebook.

        Args:
            documents: List of document dicts from the web crawler.

        Returns:
            Dict mapping strategy name → chunk results.
            Failed strategies are logged and excluded from the result.
        """
        results: Dict[str, Any] = {}
        for strategy in self._strategies:
            try:
                results[strategy] = self.chunk(documents, strategy)
                logger.info("Strategy '%s' completed successfully", strategy)
            except Exception as e:
                logger.error("Strategy '%s' failed: %s", strategy, e, exc_info=True)
        return results


# ============================================================================
# Public Exports
# ============================================================================

__all__ = [
    "semantic_chunk",
    "fixed_chunk",
    "sliding_chunk",
    "parent_child_chunk",
    "late_chunk_index",
    "late_chunk_split",
    "ChunkingService",
    "count_tokens",
]
