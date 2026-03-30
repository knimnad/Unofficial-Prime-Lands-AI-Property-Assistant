"""
Smart Router — The Hybrid Architecture combining CAG + CRAG for production.

Implements the full routing logic from the architecture diagram:

    User Query → ROUTER (The Brain)
                    │
                    ├── Cache Hit? ──Yes──→ Instant Answer (from CAG cache)
                    │
                    No
                    │
                    ├── Run RAG (hybrid retrieval: BM25 + dense → RRF → reranker)
                    │
                    ├── Confidence High? ──Yes──→ Return & Cache
                    │
                    No
                    │
                    └── Trigger CRAG (Correction Loop) → Return & Cache

This combines:
- CAGService: Semantic cache lookup (near-0s latency on hit)
- RAGService: Standard hybrid retrieval + generation
- CRAGService: Self-correcting retrieval with expanded k

Avg Latency: ~3.6s | Speedup: ~34% (due to cache hits skipping retrieval)

Usage:
    from context_engineering.application.chat_service.smart_router import SmartRouter

    router = SmartRouter(
        rag_service=rag_service,
        cag_service=cag_service,
        crag_service=crag_service,
    )
    result = router.route("3 bed house Malabe under 50M")
    print(result['answer'])
    print(result['routing_path'])   # 'cache_hit' | 'rag' | 'crag'
"""

import logging
import time
from typing import Any, Dict, List, Optional

from context_engineering.application.chat_service.cag_service import CAGService
from context_engineering.application.chat_service.crag_service import CRAGService
from context_engineering.application.chat_service.rag_service import RAGService
from context_engineering.config import CRAG_CONFIDENCE_THRESHOLD
from context_engineering.domain.utils import calculate_confidence

logger = logging.getLogger(__name__)


class SmartRouter:
    """The Brain — routes queries through CAG → RAG → CRAG as needed.

    Routing logic:
    1. **CAG check**: Semantic cache lookup (FAQs + history).
       If hit → instant answer (0ms generation, cached).
    2. **RAG**: Hybrid retrieval (BM25 + dense → RRF → cross-encoder reranker)
       + LLM generation. If confidence >= threshold → return & cache.
    3. **CRAG**: Corrective retrieval with expanded k.
       Return whatever CRAG produces & cache it.

    Args:
        rag_service: RAGService instance (hybrid retrieval + generation).
        cag_service: CAGService instance (semantic cache layer).
        crag_service: CRAGService instance (corrective retrieval).
        confidence_threshold: Minimum confidence to accept RAG result
            without triggering CRAG correction.

    Usage:
        router = SmartRouter(rag_service, cag_service, crag_service)
        result = router.route("3 bed house Malabe")
    """

    def __init__(
        self,
        rag_service: RAGService,
        cag_service: CAGService,
        crag_service: CRAGService,
        confidence_threshold: float = CRAG_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.rag_service = rag_service
        self.cag_service = cag_service
        self.crag_service = crag_service
        self.confidence_threshold = confidence_threshold

        # Session metrics
        self._route_counts = {"cache_hit": 0, "rag": 0, "crag": 0}
        self._total_queries = 0

        logger.info(
            "SmartRouter initialised | confidence_threshold=%.2f",
            confidence_threshold,
        )

    # =========================================================================
    # Core Routing
    # =========================================================================

    def route(
        self,
        query: str,
        use_cache: bool = True,
        confidence_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Route a query through the CAG → RAG → CRAG pipeline.

        This is the main entry point — the "brain" of the system.

        Args:
            query: User question about properties.
            use_cache: Whether to check CAG cache first.
            confidence_threshold: Override the default threshold for this query.

        Returns:
            Dict with:
            - ``answer``: Generated answer string
            - ``evidence_urls``: Deduplicated source URLs
            - ``routing_path``: ``'cache_hit'`` | ``'rag'`` | ``'crag'``
            - ``cache_hit``: Whether answer came from cache
            - ``confidence``: Final confidence score (None for cache hits)
            - ``correction_applied``: Whether CRAG correction was triggered
            - ``generation_time``: Total time (seconds)
            - ``num_docs``: Number of evidence docs (0 for cache hits)
        """
        threshold = confidence_threshold or self.confidence_threshold
        self._total_queries += 1
        total_start = time.time()

        logger.info("SmartRouter.route | query='%s'", query[:80])

        # ==============================================================
        # Step 1: CAG — Check cache (FAQs first, then history)
        # ==============================================================
        if use_cache:
            cached = self.cag_service.cache.get(query)

            if cached:
                elapsed = time.time() - total_start
                self._route_counts["cache_hit"] += 1

                logger.info(
                    "Route: CACHE HIT (%s) | similarity=%.3f time=%.1fms",
                    cached.get("source", "unknown"),
                    cached.get("similarity_score", 1.0),
                    elapsed * 1000,
                )

                return {
                    "answer": cached["answer"],
                    "evidence_urls": cached.get("evidence_urls", []),
                    "routing_path": "cache_hit",
                    "cache_hit": True,
                    "cache_source": cached.get("source", "unknown"),
                    "similarity_score": cached.get("similarity_score", 1.0),
                    "matched_query": cached.get("matched_query", query),
                    "confidence": None,
                    "correction_applied": False,
                    "generation_time": elapsed,
                    "num_docs": 0,
                }

        # ==============================================================
        # Step 2: RAG — Hybrid retrieval + generation
        # ==============================================================
        logger.info("Route: Cache miss → running RAG (hybrid retrieval)")

        rag_result = self.rag_service.generate(query)
        evidence = rag_result.get("evidence", [])
        confidence = calculate_confidence(evidence, query)

        logger.info(
            "RAG result | confidence=%.2f threshold=%.2f docs=%d",
            confidence, threshold, len(evidence),
        )

        # ==============================================================
        # Step 2b: Confidence check — accept or correct?
        # ==============================================================
        if confidence >= threshold:
            # Confidence is high → accept RAG result and cache it
            elapsed = time.time() - total_start
            self._route_counts["rag"] += 1

            logger.info("Route: RAG accepted (confidence=%.2f >= %.2f)", confidence, threshold)

            result = {
                "answer": rag_result["answer"],
                "evidence_urls": rag_result["evidence_urls"],
                "routing_path": "rag",
                "cache_hit": False,
                "confidence": confidence,
                "correction_applied": False,
                "generation_time": elapsed,
                "num_docs": rag_result["num_docs"],
                "evidence": evidence,
            }

            # Cache for future lookups
            if use_cache:
                self.cag_service.cache.set(query, result)

            return result

        # ==============================================================
        # Step 3: CRAG — Corrective retrieval (confidence too low)
        # ==============================================================
        logger.info(
            "Route: Low confidence (%.2f < %.2f) → triggering CRAG correction",
            confidence, threshold,
        )

        crag_result = self.crag_service.generate(
            query,
            confidence_threshold=threshold,
            verbose=False,
        )

        elapsed = time.time() - total_start
        self._route_counts["crag"] += 1

        logger.info(
            "Route: CRAG complete | confidence=%.2f→%.2f correction=%s",
            crag_result["confidence_initial"],
            crag_result["confidence_final"],
            crag_result["correction_applied"],
        )

        result = {
            "answer": crag_result["answer"],
            "evidence_urls": crag_result["evidence_urls"],
            "routing_path": "crag",
            "cache_hit": False,
            "confidence": crag_result["confidence_final"],
            "confidence_initial": crag_result["confidence_initial"],
            "correction_applied": crag_result["correction_applied"],
            "generation_time": elapsed,
            "num_docs": crag_result["docs_used"],
            "evidence": crag_result.get("evidence", []),
        }

        # Cache corrected result for future lookups
        if use_cache:
            self.cag_service.cache.set(query, result)

        return result

    # =========================================================================
    # Batch Processing
    # =========================================================================

    def batch_route(
        self,
        queries: List[str],
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        """Route multiple queries through the pipeline.

        Args:
            queries: List of user questions.
            use_cache: Whether to check CAG cache.

        Returns:
            List of result dicts (same format as :meth:`route`).
        """
        results = []
        for query in queries:
            results.append(self.route(query, use_cache=use_cache))
        return results

    # =========================================================================
    # Statistics
    # =========================================================================

    def stats(self) -> Dict[str, Any]:
        """Get routing statistics for the current session.

        Returns:
            Dict with route counts, percentages, and cache stats.
        """
        total = self._total_queries or 1  # avoid division by zero

        return {
            "total_queries": self._total_queries,
            "cache_hits": self._route_counts["cache_hit"],
            "rag_direct": self._route_counts["rag"],
            "crag_corrections": self._route_counts["crag"],
            "cache_hit_rate": f"{self._route_counts['cache_hit'] / total:.1%}",
            "rag_rate": f"{self._route_counts['rag'] / total:.1%}",
            "crag_rate": f"{self._route_counts['crag'] / total:.1%}",
            "cache_stats": self.cag_service.cache_stats(),
        }

    def reset_stats(self) -> None:
        """Reset session routing counters."""
        self._route_counts = {"cache_hit": 0, "rag": 0, "crag": 0}
        self._total_queries = 0


__all__ = ["SmartRouter"]
