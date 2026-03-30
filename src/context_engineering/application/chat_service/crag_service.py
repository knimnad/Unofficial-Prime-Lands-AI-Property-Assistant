"""
CRAG (Corrective RAG) service with self-correcting retrieval.

Provides:
- CRAGService: Self-correcting RAG with confidence scoring
- Automatic corrective retrieval on low confidence
- Better grounding and reduced hallucinations for property queries

Workflow:
    1. Initial retrieval via hybrid pipeline (k=4)
    2. Calculate confidence score (keyword overlap + richness + diversity)
    3. If low: Corrective retrieval (k=8, expanded)
    4. Generate with best evidence

Benefits:
- Better accuracy for complex property queries
- Reduces hallucinations about prices and availability
- Automatic self-correction without user intervention
"""

import logging
import time
from typing import Any, Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from context_engineering.config import (
    CRAG_CONFIDENCE_THRESHOLD,
    CRAG_EXPANDED_K,
    TOP_K_RESULTS,
)
from context_engineering.domain.prompts.rag_templates import RAG_TEMPLATE
from context_engineering.domain.utils import calculate_confidence, format_docs

logger = logging.getLogger(__name__)


class CRAGService:
    """Corrective RAG service with automatic self-correction.

    Uses the hybrid retriever (BM25 + Qdrant dense → RRF → cross-encoder)
    for both initial and corrective retrieval passes.

    Features:
    - Initial retrieval with confidence scoring
    - Automatic corrective retrieval if confidence below threshold
    - Detailed metrics for debugging and evaluation

    Args:
        retriever: Any LCEL-compatible retriever (typically the hybrid
            retriever from :func:`~hybrid_retriever.build_hybrid_retriever`).
        llm: LangChain LLM instance.
        initial_k: Number of docs for initial retrieval.
        expanded_k: Number of docs for corrective retrieval.

    Usage:
        retriever = build_hybrid_retriever(documents=chunks)
        llm = get_chat_llm()
        service = CRAGService(retriever, llm)
        result = service.generate("3 bed house Malabe under 50M")
        print(result['confidence_final'], result['correction_applied'])
    """

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        initial_k: int = TOP_K_RESULTS,
        expanded_k: int = CRAG_EXPANDED_K,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.initial_k = initial_k
        self.expanded_k = expanded_k
        self._default_reranker_top_n = self._find_reranker_top_n(retriever)

        self.prompt = ChatPromptTemplate.from_template(RAG_TEMPLATE)

        logger.info(
            "CRAGService initialised | initial_k=%d expanded_k=%d",
            initial_k, expanded_k,
        )

    def _find_reranker_top_n(self, obj: Any, seen: Optional[set[int]] = None) -> Optional[int]:
        """Find the current reranker top_n inside a nested retriever pipeline."""
        if seen is None:
            seen = set()

        obj_id = id(obj)
        if obj is None or obj_id in seen:
            return None
        seen.add(obj_id)

        top_n = getattr(obj, "top_n", None)
        if isinstance(top_n, int):
            return top_n

        for attr_name in ("base_compressor", "base_retriever", "retriever", "compressor"):
            child = getattr(obj, attr_name, None)
            found = self._find_reranker_top_n(child, seen)
            if found is not None:
                return found

        for child in getattr(obj, "retrievers", []) or []:
            found = self._find_reranker_top_n(child, seen)
            if found is not None:
                return found

        return None

    def _configure_retrieval(self, k: int, reranker_top_n: Optional[int] = None) -> None:
        """Propagate retrieval depth through the nested hybrid retriever pipeline.

        The CRAG service receives a ContextualCompressionRetriever wrapping an
        EnsembleRetriever and a CrossEncoderReranker. Updating only the top-level
        retriever does nothing because the effective `k` lives in the nested BM25
        and vector retrievers, while the reranker `top_n` caps the final output.
        """

        def _walk(obj: Any, seen: set[int]) -> None:
            obj_id = id(obj)
            if obj is None or obj_id in seen:
                return
            seen.add(obj_id)

            search_kwargs = getattr(obj, "search_kwargs", None)
            if isinstance(search_kwargs, dict):
                search_kwargs["k"] = k

            if hasattr(obj, "k") and isinstance(getattr(obj, "k"), int):
                obj.k = k

            if reranker_top_n is not None and hasattr(obj, "top_n") and isinstance(getattr(obj, "top_n"), int):
                obj.top_n = reranker_top_n

            for attr_name in ("base_compressor", "base_retriever", "retriever", "compressor"):
                _walk(getattr(obj, attr_name, None), seen)

            for child in getattr(obj, "retrievers", []) or []:
                _walk(child, seen)

        _walk(self.retriever, set())

    def generate(
        self,
        query: str,
        confidence_threshold: float = CRAG_CONFIDENCE_THRESHOLD,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Generate answer with CRAG (Corrective RAG).

        Workflow:
        1. Initial retrieval via hybrid pipeline (k=initial_k)
        2. Calculate confidence score
        3. If confidence < threshold: corrective retrieval (k=expanded_k)
        4. Generate answer with best evidence

        Args:
            query: User question about properties.
            confidence_threshold: Minimum confidence score (0.0–1.0).
            verbose: Log detailed progress.

        Returns:
            Dict with:
            - ``answer``: Generated answer
            - ``confidence_initial``: Initial confidence score
            - ``confidence_final``: Final confidence score
            - ``correction_applied``: Whether corrective retrieval was used
            - ``docs_used``: Number of documents in final generation
            - ``generation_time``: Total time taken (seconds)
            - ``evidence_urls``: List of source URLs
            - ``evidence``: List of Document objects
        """
        logger.debug("CRAGService.generate | query='%s' threshold=%.2f", query, confidence_threshold)

        total_start = time.time()

        # ---- Step 1: Initial retrieval (hybrid) ----
        self._configure_retrieval(
            k=self.initial_k,
            reranker_top_n=self._default_reranker_top_n,
        )

        docs_initial = self.retriever.invoke(query)
        confidence_initial = calculate_confidence(docs_initial, query)

        logger.info(
            "Initial retrieval | docs=%d confidence=%.2f",
            len(docs_initial), confidence_initial,
        )

        # ---- Step 2: Check if correction needed ----
        if confidence_initial >= confidence_threshold:
            final_docs = docs_initial
            confidence_final = confidence_initial
            correction_applied = False
            logger.info("Confidence sufficient — skipping corrective retrieval")
        else:
            # ---- Step 3: Corrective retrieval (expanded k) ----
            logger.info(
                "Low confidence (%.2f < %.2f) — applying corrective retrieval (k=%d)",
                confidence_initial, confidence_threshold, self.expanded_k,
            )

            self._configure_retrieval(
                k=self.expanded_k,
                reranker_top_n=max(self.expanded_k, self._default_reranker_top_n or 0),
            )

            docs_corrected = self.retriever.invoke(query)
            confidence_final = calculate_confidence(docs_corrected, query)

            improvement = (confidence_final - confidence_initial) * 100
            logger.info(
                "Corrective retrieval | docs=%d confidence=%.2f improvement=+%.1f%%",
                len(docs_corrected), confidence_final, improvement,
            )

            final_docs = docs_corrected
            correction_applied = True

        # ---- Step 4: Generate answer ----
        gen_start = time.time()

        context = format_docs(final_docs)
        prompt_input = {"context": context, "question": query}
        answer = (self.prompt | self.llm | StrOutputParser()).invoke(prompt_input)

        gen_time = time.time() - gen_start
        total_time = time.time() - total_start

        # Extract evidence URLs
        evidence_urls = list(dict.fromkeys(
            doc.metadata.get("source_url") or doc.metadata.get("url") or doc.metadata.get("source", "")
            for doc in final_docs
        ))

        logger.info(
            "CRAGService.generate done | correction=%s confidence=%.2f→%.2f gen=%.1fs total=%.1fs",
            correction_applied, confidence_initial, confidence_final, gen_time, total_time,
        )

        # Reset shared retriever state so other services (RAG/CAG/Router)
        # don't inherit expanded corrective settings (k/top_n=8).
        self._configure_retrieval(
            k=self.initial_k,
            reranker_top_n=self._default_reranker_top_n,
        )

        return {
            "answer": answer,
            "confidence_initial": confidence_initial,
            "confidence_final": confidence_final,
            "correction_applied": correction_applied,
            "docs_used": len(final_docs),
            "generation_time": total_time,
            "evidence_urls": evidence_urls,
            "evidence": final_docs,
        }

    def batch_generate(
        self,
        queries: List[str],
        confidence_threshold: float = CRAG_CONFIDENCE_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """Generate answers for multiple queries with CRAG.

        Args:
            queries: List of user questions.
            confidence_threshold: Minimum confidence score.

        Returns:
            List of result dicts (same format as :meth:`generate`).
        """
        results = []
        for query in queries:
            results.append(self.generate(query, confidence_threshold, verbose=False))
        return results

    def analyze_confidence(self, query: str) -> Dict[str, Any]:
        """Analyze confidence without generating an answer (for debugging).

        Args:
            query: User question.

        Returns:
            Dict with confidence metrics at initial and expanded k.
        """
        # Initial retrieval
        self._configure_retrieval(
            k=self.initial_k,
            reranker_top_n=self._default_reranker_top_n,
        )
        docs_initial = self.retriever.invoke(query)
        confidence_initial = calculate_confidence(docs_initial, query)

        # Expanded retrieval
        self._configure_retrieval(
            k=self.expanded_k,
            reranker_top_n=max(self.expanded_k, self._default_reranker_top_n or 0),
        )
        docs_expanded = self.retriever.invoke(query)
        confidence_expanded = calculate_confidence(docs_expanded, query)

        # Restore defaults after diagnostics as well.
        self._configure_retrieval(
            k=self.initial_k,
            reranker_top_n=self._default_reranker_top_n,
        )

        return {
            "query": query,
            "confidence_initial": confidence_initial,
            "confidence_expanded": confidence_expanded,
            "improvement": confidence_expanded - confidence_initial,
            "docs_initial": len(docs_initial),
            "docs_expanded": len(docs_expanded),
        }


__all__ = ["CRAGService"]
