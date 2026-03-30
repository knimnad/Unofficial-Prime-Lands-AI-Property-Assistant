"""
RAG (Retrieval-Augmented Generation) service using modern LangChain LCEL.

Uses hybrid retrieval (BM25 + Qdrant dense → RRF → cross-encoder) instead
of a plain VectorStoreRetriever, giving better accuracy for property queries
that mix exact terms (price, bedrooms) with semantic meaning.

Provides:
- build_rag_chain: Create modern LCEL RAG chain (accepts any retriever)
- RAGService: High-level RAG orchestration class with timing metrics

Architecture (hybrid retrieval):
    Query
      ├── BM25Retriever ──────────────────────────┐
      └── QdrantVectorStore.as_retriever() ───────┴── EnsembleRetriever (RRF)
                                                              │
                                                 CrossEncoderReranker (bge-reranker-v2-m3)
                                                              │
                                               Format Docs → Prompt → LLM → Parse → Answer

Modern LCEL approach (NOT legacy chains):
    rag_chain = (
        RunnableParallel({"context": retriever | format_docs, "question": RunnablePassthrough()})
        | prompt
        | llm
        | StrOutputParser()
    )

Usage:
    from context_engineering.application.chat_service.rag_service import RAGService
    from context_engineering.application.chat_service.hybrid_retriever import build_hybrid_retriever

    retriever = build_hybrid_retriever(documents=chunks)
    service = RAGService(retriever, llm)
    result = service.generate("3 bed house in Malabe under 50M")
    print(result['answer'])
    print(result['evidence_urls'])
"""

import logging
import time
from typing import Any, AsyncIterator, Dict, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough

from context_engineering.config import TOP_K_RESULTS
from context_engineering.domain.prompts.rag_templates import RAG_TEMPLATE
from context_engineering.domain.utils import format_docs

logger = logging.getLogger(__name__)


# ============================================================================
# LCEL Chain Factory
# ============================================================================

def build_rag_chain(
    retriever: Any,
    llm: Any,
    k: int = TOP_K_RESULTS,
    template: str = RAG_TEMPLATE,
) -> Runnable:
    """Build modern RAG chain using LangChain Expression Language (LCEL).

    Uses Runnables and the ``|`` operator — the modern LangChain way.
    NO legacy chains (RetrievalQA, create_stuff_documents_chain, etc.)

    The ``retriever`` can be any LCEL-compatible retriever:
    - Hybrid retriever from :func:`hybrid_retriever.build_hybrid_retriever`
    - Plain ``VectorStoreRetriever`` from ``qdrant.as_retriever()``
    - ``EnsembleRetriever`` without reranking

    Chain structure::

        1. RunnableParallel  → retrieves docs + passes question through
        2. format_docs       → converts docs to context string
        3. Prompt            → fills template with context + question
        4. LLM               → generates answer
        5. StrOutputParser   → extracts string from LLM response

    Args:
        retriever: Any LCEL-compatible retriever.
        llm: LangChain LLM instance (ChatOpenAI, etc.)
        k: Number of docs to retrieve (updates ``search_kwargs`` if retriever
            supports it).
        template: Prompt template string.

    Returns:
        Runnable chain that accepts a query string and returns the answer.

    Examples:
        >>> chain = build_rag_chain(retriever, llm)
        >>> answer = chain.invoke("3 bed house near Malabe under 50M?")
    """
    # Update retriever k if it has search_kwargs (dense/vector retrievers)
    if k != TOP_K_RESULTS and hasattr(retriever, "search_kwargs"):
        retriever.search_kwargs["k"] = k

    # Create prompt template (Runnable)
    rag_prompt = ChatPromptTemplate.from_template(template)

    # BUILD THE CHAIN (Modern LCEL approach)
    rag_chain = (
        RunnableParallel(
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
        )
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def build_answer_chain(
    llm: Any,
    template: str = RAG_TEMPLATE,
) -> Runnable:
    """Build the answer-only LCEL chain fed with pre-retrieved context."""
    rag_prompt = ChatPromptTemplate.from_template(template)
    return rag_prompt | llm | StrOutputParser()


# ============================================================================
# RAGService Class
# ============================================================================

class RAGService:
    """High-level RAG service for property question answering.

    Encapsulates:
    - RAG chain management (hybrid retriever + LCEL)
    - Retrieval + generation with evidence tracking
    - Timing metrics for performance evaluation
    - Sync ``generate()`` / ``stream()`` / ``batch()``
    - Async ``agenerate()`` / ``astream()``

    Args:
        retriever: Pre-built retriever (typically from
            :func:`~hybrid_retriever.build_hybrid_retriever`).
        llm: LangChain LLM instance.
        k: Number of documents to retrieve.

    Usage:
        >>> retriever = build_hybrid_retriever(documents=chunks)
        >>> llm = get_chat_llm()
        >>> service = RAGService(retriever, llm)
        >>> result = service.generate("3 bed house Malabe 50M")
        >>> print(result['answer'])
        >>> print(result['evidence_urls'])
    """

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        k: int = TOP_K_RESULTS,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.chain = build_rag_chain(retriever, llm, k)
        self.answer_chain = build_answer_chain(llm)
        logger.info("RAGService initialised | k=%d", k)

    @staticmethod
    def _build_prompt_input(query: str, evidence: List[Any]) -> Dict[str, str]:
        """Convert retrieved evidence into the prompt payload expected by the LLM."""
        return {
            "context": format_docs(evidence),
            "question": query,
        }

    @staticmethod
    def _extract_evidence_urls(evidence: List[Any]) -> List[str]:
        """Extract deduplicated source URLs from retrieved evidence."""
        return list(dict.fromkeys(
            doc.metadata.get("source_url") or doc.metadata.get("url") or doc.metadata.get("source", "")
            for doc in evidence
        ))

    # ------------------------------------------------------------------
    # Synchronous
    # ------------------------------------------------------------------

    def generate(self, query: str) -> Dict[str, Any]:
        """Generate answer for a property query using RAG.

        Args:
            query: User question (e.g. "3 bed house near Malabe").

        Returns:
            Dict with:
            - ``answer``: Generated answer string
            - ``evidence``: List of retrieved Document objects
            - ``evidence_urls``: Deduplicated source URLs
            - ``generation_time``: Seconds taken (float)
            - ``num_docs``: Number of chunks retrieved
        """
        logger.debug("RAGService.generate | query='%s'", query)
        start = time.time()

        try:
            # Retrieve evidence (hybrid: BM25 + dense → RRF → rerank)
            evidence = self.retriever.invoke(query)

            # Generate answer from the evidence already retrieved above.
            answer = self.answer_chain.invoke(self._build_prompt_input(query, evidence))

            elapsed = time.time() - start

            evidence_urls = self._extract_evidence_urls(evidence)

            return {
                "answer": answer,
                "evidence": evidence,
                "evidence_urls": evidence_urls,
                "generation_time": elapsed,
                "num_docs": len(evidence),
            }
        except Exception as e:
            logger.error("RAGService.generate failed: %s", e, exc_info=True)
            raise

    def stream(self, query: str):
        """Stream answer generation (for real-time UI).

        Args:
            query: User question.

        Yields:
            String chunks as they are generated by the LLM.
        """
        logger.debug("RAGService.stream | query='%s'", query)
        try:
            evidence = self.retriever.invoke(query)
            for chunk in self.answer_chain.stream(self._build_prompt_input(query, evidence)):
                yield chunk
        except Exception as e:
            logger.error("RAGService.stream failed: %s", e, exc_info=True)
            raise

    def batch(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Generate answers for multiple queries sequentially.

        Args:
            queries: List of user questions.

        Returns:
            List of result dicts (same format as :meth:`generate`).
        """
        results = []
        for query in queries:
            results.append(self.generate(query))
        return results

    # ------------------------------------------------------------------
    # Asynchronous
    # ------------------------------------------------------------------

    async def agenerate(self, query: str) -> Dict[str, Any]:
        """Generate answer asynchronously.

        Args:
            query: User question.

        Returns:
            Same dict structure as :meth:`generate`.
        """
        logger.debug("RAGService.agenerate | query='%s'", query)
        start = time.time()

        try:
            evidence = await self.retriever.ainvoke(query)
            answer = await self.answer_chain.ainvoke(self._build_prompt_input(query, evidence))
            elapsed = time.time() - start

            evidence_urls = self._extract_evidence_urls(evidence)

            return {
                "answer": answer,
                "evidence": evidence,
                "evidence_urls": evidence_urls,
                "generation_time": elapsed,
                "num_docs": len(evidence),
            }
        except Exception as e:
            logger.error("RAGService.agenerate failed: %s", e, exc_info=True)
            raise

    async def astream(self, query: str) -> AsyncIterator[str]:
        """Stream answer generation asynchronously.

        Args:
            query: User question.

        Yields:
            Answer tokens as they are generated.
        """
        logger.debug("RAGService.astream | query='%s'", query)
        try:
            evidence = await self.retriever.ainvoke(query)
            async for token in self.answer_chain.astream(self._build_prompt_input(query, evidence)):
                yield token
        except Exception as e:
            logger.error("RAGService.astream failed: %s", e, exc_info=True)
            raise

    async def abatch(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Process multiple queries concurrently.

        Args:
            queries: List of property questions.

        Returns:
            List of result dicts (same structure as :meth:`generate`).
        """
        import asyncio
        return await asyncio.gather(*[self.agenerate(q) for q in queries])


__all__ = ["build_rag_chain", "build_answer_chain", "RAGService"]
