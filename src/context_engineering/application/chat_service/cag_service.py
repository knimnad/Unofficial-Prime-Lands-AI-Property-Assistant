"""
CAG (Cache-Augmented Generation) service combining caching with RAG.

Provides:
- CAGService: RAG with intelligent semantic caching
- Static FAQs: Predefined property questions always cached
- Dynamic History: User queries with 24-hour TTL
- Instant responses for cached queries

Workflow:
    Query → Embed → Check FAQs (semantic) → Check History (semantic)
    → Hit? Return cached / Miss? RAG + Cache result

Benefits:
- Near-0s latency for cache hits
- Zero API costs for cached queries
- Semantic matching catches paraphrased property questions
- Lightweight: only new queries need embedding
- Two-tier: Static FAQs + Dynamic History (24h TTL)
"""

import logging
import time
from typing import Any, Dict, List

from context_engineering.application.chat_service.cag_cache import CAGCache
from context_engineering.application.chat_service.rag_service import RAGService

logger = logging.getLogger(__name__)


class CAGService:
    """Cache-Augmented Generation service with semantic matching.

    Two-tier caching:
    1. Static FAQs: Predefined property questions, never expire
    2. Dynamic History: User queries, 24-hour TTL

    All lookups use lightweight semantic similarity (cosine of embeddings).

    Args:
        rag_service: RAGService instance for generation on cache misses.
        cache: CAGCache instance for semantic lookup and storage.

    Usage:
        cache = CAGCache(cache_dir=Path("data/cache"), embedder=embedder)
        cag_service = CAGService(rag_service, cache)

        cag_service.load_faqs(["What projects are in Malabe?", ...])
        cag_service.warm_faqs()

        result = cag_service.generate("Tell me about Malabe projects")
        # cache_hit: True, source: 'faq', similarity: 0.94
    """

    def __init__(self, rag_service: RAGService, cache: CAGCache) -> None:
        self.rag_service = rag_service
        self.cache = cache

        # Session hit-rate tracking
        self._hits = 0
        self._misses = 0
        self._faq_hits = 0
        self._history_hits = 0

        logger.info("CAGService initialised | threshold=%.2f", cache.similarity_threshold)

    @property
    def hit_rate(self) -> float:
        """Return cache hit rate (0.0 to 1.0)."""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    # =========================================================================
    # FAQ Management
    # =========================================================================

    def load_faqs(self, faq_queries: List[str]) -> int:
        """Load FAQ questions into cache (without responses).

        Call :meth:`warm_faqs` after to generate responses via RAG.

        Args:
            faq_queries: List of FAQ questions.

        Returns:
            Number of new FAQs loaded.
        """
        count = self.cache.load_faqs(faq_queries)
        logger.info("Loaded %d FAQs into cache", count)
        return count

    def warm_faqs(self, verbose: bool = True) -> Dict[str, Any]:
        """Generate responses for all pending FAQs via RAG.

        Args:
            verbose: Log progress to stdout.

        Returns:
            Dict with ``warmed`` count and ``total_time``.
        """
        pending = self.cache.get_pending_faqs()

        if not pending:
            logger.info("All FAQs already have responses")
            return {"warmed": 0, "total_time": 0.0}

        warmed = 0
        start_time = time.perf_counter()

        for i, query in enumerate(pending):
            logger.info("Warming FAQ [%d/%d]: %s", i + 1, len(pending), query[:60])

            rag_result = self.rag_service.generate(query)

            self.cache.update_faq_response(query, {
                "answer": rag_result["answer"],
                "evidence_urls": rag_result["evidence_urls"],
            })
            warmed += 1

        total_time = time.perf_counter() - start_time
        logger.info("FAQ warming complete | warmed=%d time=%.1fs", warmed, total_time)

        return {"warmed": warmed, "total_time": total_time}

    def list_faqs(self) -> List[Dict[str, Any]]:
        """List all FAQ entries with their status."""
        return self.cache.list_faqs()

    # =========================================================================
    # Generation
    # =========================================================================

    def generate(
        self,
        query: str,
        use_cache: bool = True,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Generate answer with cache-augmented generation.

        Lookup order:
        1. Check FAQs (static, never expire)
        2. Check History (dynamic, 24h TTL)
        3. If miss: run RAG and add to history

        Args:
            query: User question about properties.
            use_cache: Whether to use cache (default True).
            verbose: Print cache hit/miss logs.

        Returns:
            Dict with:
            - ``answer``: Generated answer
            - ``evidence_urls``: Source URLs
            - ``cache_hit``: Whether answer came from cache
            - ``cache_source``: ``'faq'``, ``'history'``, or ``None``
            - ``generation_time``: Time taken (seconds)
            - ``similarity_score``: Similarity of matched query (cache hits)
            - ``matched_query``: The cached query that matched (cache hits)
        """
        logger.debug("CAGService.generate | query='%s' use_cache=%s", query, use_cache)

        # Step 1: Check cache (FAQs first, then history)
        if use_cache:
            lookup_start = time.perf_counter()
            cached = self.cache.get(query)
            lookup_time = time.perf_counter() - lookup_start

            if cached:
                self._hits += 1
                source = cached.get("source", "unknown")
                similarity = cached.get("similarity_score", 1.0)
                matched_query = cached.get("matched_query", query)

                if source == "faq":
                    self._faq_hits += 1
                else:
                    self._history_hits += 1

                logger.info(
                    "Cache HIT (%s) | similarity=%.3f lookup=%.1fms",
                    source.upper(), similarity, lookup_time * 1000,
                )
                if verbose:
                    display = matched_query[:60] + "..." if len(matched_query) > 60 else matched_query
                    logger.info("Matched query: '%s'", display)

                return {
                    "answer": cached["answer"],
                    "evidence_urls": cached.get("evidence_urls", []),
                    "cache_hit": True,
                    "cache_source": source,
                    "generation_time": lookup_time,
                    "lookup_time": lookup_time,
                    "similarity_score": similarity,
                    "matched_query": matched_query,
                }

            self._misses += 1
            logger.debug("Cache MISS | lookup=%.1fms, running RAG", lookup_time * 1000)

        # Step 2: Run RAG (hybrid retrieval)
        rag_result = self.rag_service.generate(query)

        result = {
            "answer": rag_result["answer"],
            "evidence_urls": rag_result["evidence_urls"],
            "cache_hit": False,
            "cache_source": None,
            "generation_time": rag_result["generation_time"],
            "num_docs": rag_result["num_docs"],
        }

        # Step 3: Cache to history for future lookups
        if use_cache:
            cache_start = time.perf_counter()
            self.cache.set(query, result)
            cache_time = time.perf_counter() - cache_start
            logger.debug("Cached to history | %.1fms", cache_time * 1000)

        return result

    # =========================================================================
    # History Management
    # =========================================================================

    def get_recent_queries(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent queries from history (within TTL).

        Args:
            limit: Maximum number to return.

        Returns:
            List of query info sorted by recency.
        """
        return self.cache.get_history_queries(limit)

    def warm_cache(self, queries: List[str], verbose: bool = True) -> Dict[str, Any]:
        """Pre-populate history cache with queries.

        For FAQs, use :meth:`load_faqs` + :meth:`warm_faqs` instead.

        Args:
            queries: List of queries to pre-cache.
            verbose: Show progress.

        Returns:
            Dict with ``cached`` / ``skipped`` counts and ``total_time``.
        """
        cached_count = 0
        skipped_count = 0
        start_time = time.perf_counter()

        for i, query in enumerate(queries):
            logger.info("Warming cache [%d/%d]: %s", i + 1, len(queries), query[:60])

            if query not in self.cache:
                self.generate(query, use_cache=True, verbose=False)
                cached_count += 1
            else:
                skipped_count += 1
                logger.debug("Already cached, skipping")

        total_time = time.perf_counter() - start_time
        logger.info(
            "Cache warming complete | new=%d skipped=%d time=%.1fs",
            cached_count, skipped_count, total_time,
        )

        return {
            "cached": cached_count,
            "skipped": skipped_count,
            "total_time": total_time,
        }

    # =========================================================================
    # Statistics & Management
    # =========================================================================

    def cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics including hit rates by source.

        Returns:
            Dict with cache metrics and session stats.
        """
        stats = self.cache.stats()
        stats["session_hits"] = self._hits
        stats["session_misses"] = self._misses
        stats["session_faq_hits"] = self._faq_hits
        stats["session_history_hits"] = self._history_hits
        stats["session_hit_rate"] = f"{self.hit_rate:.1%}"
        return stats

    def clear_cache(self, clear_faqs: bool = False) -> None:
        """Clear cache.

        Args:
            clear_faqs: If True, also clear FAQ cache (default preserves FAQs).
        """
        self.cache.clear(clear_faqs=clear_faqs)
        logger.info("Cache cleared | clear_faqs=%s", clear_faqs)

    def reset_stats(self) -> None:
        """Reset session hit/miss counters."""
        self._hits = 0
        self._misses = 0
        self._faq_hits = 0
        self._history_hits = 0


__all__ = ["CAGService"]
