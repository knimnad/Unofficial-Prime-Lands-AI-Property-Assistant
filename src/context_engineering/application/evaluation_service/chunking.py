"""
Fair chunking-strategy evaluation built on the project's retrieval services.

Why this exists:
    The notebook benchmark compared chunking strategies with two avoidable
    sources of bias:

    1. Every strategy reused the same full-page corpus for BM25, so the sparse
       side of the "hybrid" retriever was effectively identical.
    2. Parent-child and late chunking were evaluated as if they were plain
       chunk stores, without parent hydration or query-time late splitting.

This module fixes those issues by:
    - building BM25 from each strategy's own chunks,
    - preserving the Qdrant collection per strategy,
    - wrapping parent-child retrieval to return parent context,
    - wrapping late chunk retrieval to split retrieved passages at query time,
    - separating retrieval latency from end-to-end generation latency, and
    - scoring against source-level relevance judgements rather than keyword hits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import yaml
from langchain_core.documents import Document as LCDocument

from context_engineering.application.chat_service.hybrid_retriever import (
    HybridRetrieverConfig,
    build_hybrid_retriever,
)
from context_engineering.application.chat_service.rag_service import build_answer_chain
from context_engineering.application.ingest_documents_service.chunkers import (
    late_chunk_split,
)
from context_engineering.config import (
    EMBEDDING_DEVICE,
    HYBRID_RERANKER_TOP_N,
    QDRANT_API_KEY,
    QDRANT_COLLECTIONS,
    QDRANT_MODE,
    QDRANT_URL,
    RESULTS_DIR,
    TOP_K_RESULTS,
    VECTOR_DIR,
)
from context_engineering.domain.utils import format_docs
from context_engineering.infrastructure.llm_providers.llm_services import get_chat_llm

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_BENCHMARK_FILE = _PROJECT_ROOT / "config" / "chunking_benchmark.yaml"


@dataclass(frozen=True)
class EvaluationCase:
    """One judged benchmark query."""

    query: str
    relevant_source_patterns: Tuple[str, ...]
    notes: str = ""


@dataclass
class StrategyAssets:
    """Loaded artifacts and runtime objects for one chunking strategy."""

    strategy: str
    collection_name: str
    docs: List[LCDocument]
    retriever: Any
    answer_chain: Any = None
    parent_docs_by_id: Dict[str, LCDocument] = field(default_factory=dict)
    source_lookup_by_text: Dict[str, str] = field(default_factory=dict)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} at line {line_no}") from exc
    return records


def _record_to_document(record: Dict[str, Any]) -> LCDocument:
    text = (record.get("text") or record.get("content") or "").strip()
    metadata = {k: v for k, v in record.items() if k not in {"text", "content"}}
    if "source_url" not in metadata and record.get("url"):
        metadata["source_url"] = record["url"]
    return LCDocument(page_content=text, metadata=metadata)


def _normalize_source(source: str) -> str:
    return (source or "").strip().lower().rstrip("/")


def _extract_source_from_metadata(metadata: Dict[str, Any]) -> str:
    """Best-effort source URL extraction across retriever backends."""
    if not metadata:
        return ""

    for key in ("source_url", "url", "source"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    # Some retrievers can nest payload fields under a metadata object.
    nested = metadata.get("metadata")
    if isinstance(nested, dict):
        for key in ("source_url", "url", "source"):
            value = nested.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def _text_fingerprint(text: str) -> str:
    """Stable light fingerprint for chunk text matching across retrievers."""
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return normalized[:2000]


def _build_source_lookup_by_text(docs: Sequence[LCDocument]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for doc in docs:
        source = _extract_source_from_metadata(doc.metadata)
        if not source:
            continue
        fp = _text_fingerprint(doc.page_content)
        if fp and fp not in lookup:
            lookup[fp] = source
    return lookup


def _backfill_evidence_sources(
    evidence: Sequence[LCDocument],
    source_lookup_by_text: Dict[str, str],
) -> List[LCDocument]:
    """Attach source_url for hits that came back without payload metadata."""
    fixed: List[LCDocument] = []
    for doc in evidence:
        source = _extract_source_from_metadata(doc.metadata)
        if source:
            fixed.append(doc)
            continue

        fp = _text_fingerprint(doc.page_content)
        fallback_source = source_lookup_by_text.get(fp, "")
        if fallback_source:
            metadata = dict(doc.metadata)
            metadata["source_url"] = fallback_source
            fixed.append(LCDocument(page_content=doc.page_content, metadata=metadata))
        else:
            fixed.append(doc)

    return fixed


def _path_only(source: str) -> str:
    """Normalize URLs/paths so pattern matching is resilient to query/locale variants."""
    normalized = _normalize_source(source)
    if not normalized:
        return ""

    # Strip scheme/domain if present.
    marker = "://"
    if marker in normalized:
        normalized = normalized.split(marker, 1)[1]
        slash_idx = normalized.find("/")
        normalized = normalized[slash_idx:] if slash_idx >= 0 else ""

    # Drop query/hash and normalize trailing slash.
    normalized = normalized.split("?", 1)[0].split("#", 1)[0].rstrip("/")
    return normalized


def _source_matches(source: str, patterns: Sequence[str]) -> bool:
    normalized = _normalize_source(source)
    path = _path_only(source)

    for pattern in patterns:
        pat = _normalize_source(pattern)
        if not pat:
            continue
        if pat in normalized or pat in path:
            return True
    return False


def _query_terms(query: str) -> List[str]:
    cleaned = []
    for raw in query.lower().replace("-", " ").split():
        token = "".join(ch for ch in raw if ch.isalnum())
        if len(token) >= 3:
            cleaned.append(token)
    return cleaned


def _lexical_overlap_score(text: str, query: str) -> int:
    lowered = text.lower()
    return sum(1 for token in _query_terms(query) if token in lowered)


class ParentChildRetriever:
    """Retrieve child chunks, then hydrate them into parent documents."""

    def __init__(
        self,
        base_retriever: Any,
        parent_docs_by_id: Dict[str, LCDocument],
        top_k: int = TOP_K_RESULTS,
    ) -> None:
        self.base_retriever = base_retriever
        self.parent_docs_by_id = parent_docs_by_id
        self.top_k = top_k

    def invoke(self, query: str) -> List[LCDocument]:
        child_docs = self.base_retriever.invoke(query)
        hydrated: List[LCDocument] = []
        seen_parent_ids: set[str] = set()

        for child_doc in child_docs:
            parent_id = child_doc.metadata.get("parent_id")
            if not parent_id or parent_id in seen_parent_ids:
                continue

            parent_doc = self.parent_docs_by_id.get(parent_id)
            if not parent_doc:
                continue

            metadata = dict(parent_doc.metadata)
            metadata["matched_child_id"] = child_doc.metadata.get("child_id")
            metadata["matched_child_excerpt"] = child_doc.page_content[:240]
            hydrated.append(
                LCDocument(page_content=parent_doc.page_content, metadata=metadata)
            )
            seen_parent_ids.add(parent_id)

            if len(hydrated) >= self.top_k:
                break

        return hydrated

    async def ainvoke(self, query: str) -> List[LCDocument]:
        return await asyncio.to_thread(self.invoke, query)


class LateChunkRetriever:
    """Retrieve base passages, then split them around query matches."""

    def __init__(self, base_retriever: Any, top_k: int = TOP_K_RESULTS) -> None:
        self.base_retriever = base_retriever
        self.top_k = top_k

    def invoke(self, query: str) -> List[LCDocument]:
        base_docs = self.base_retriever.invoke(query)
        ranked: List[Tuple[Tuple[int, float, int], LCDocument]] = []
        seen_texts: set[str] = set()

        for base_rank, base_doc in enumerate(base_docs):
            base_source = (
                base_doc.metadata.get("source_url")
                or base_doc.metadata.get("url")
                or ""
            )
            splits = late_chunk_split(base_doc.page_content, query)

            for split in splits:
                split_text = split.get("text", "").strip()
                if not split_text or split_text in seen_texts:
                    continue

                seen_texts.add(split_text)
                overlap = _lexical_overlap_score(split_text, query)
                metadata = dict(base_doc.metadata)
                metadata["source_url"] = base_source
                metadata["late_base_rank"] = base_rank
                metadata["late_match_position"] = split.get("match_position", 0)
                metadata["late_overlap_score"] = overlap
                metadata["late_split_score"] = float(split.get("score", 0.0))

                score = (
                    overlap,
                    float(split.get("score", 0.0)),
                    -base_rank,
                )
                ranked.append(
                    (score, LCDocument(page_content=split_text, metadata=metadata))
                )

        if not ranked:
            return base_docs[: self.top_k]

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in ranked[: self.top_k]]

    async def ainvoke(self, query: str) -> List[LCDocument]:
        return await asyncio.to_thread(self.invoke, query)


class FairChunkingBenchmarkService:
    """Service-oriented, source-judged chunking comparison."""

    def __init__(
        self,
        strategy_assets: Dict[str, StrategyAssets],
        top_k: int = TOP_K_RESULTS,
        llm: Any = None,
    ) -> None:
        self.strategy_assets = strategy_assets
        self.top_k = top_k
        self.llm = llm

    @classmethod
    def build(
        cls,
        llm: Any = None,
        top_k: int = TOP_K_RESULTS,
        reranker_top_n: int = HYBRID_RERANKER_TOP_N,
        reranker_device: str = EMBEDDING_DEVICE,
        embedding_device: Optional[str] = None,
        qdrant_client: Any = None,
    ) -> "FairChunkingBenchmarkService":
        qdrant_client = qdrant_client or _open_qdrant_client()
        strategy_assets: Dict[str, StrategyAssets] = {}

        for strategy in ("semantic", "fixed", "sliding", "parent_child", "late"):
            assets = _build_strategy_assets(
                strategy=strategy,
                qdrant_client=qdrant_client,
                llm=llm,
                top_k=top_k,
                reranker_top_n=reranker_top_n,
                reranker_device=reranker_device,
                embedding_device=embedding_device,
            )
            strategy_assets[strategy] = assets

        return cls(strategy_assets=strategy_assets, top_k=top_k, llm=llm)

    def warm_up(self, query: str) -> None:
        """Warm retrievers and the optional answer chain once per strategy."""
        for assets in self.strategy_assets.values():
            try:
                docs = assets.retriever.invoke(query)
                if assets.answer_chain is not None:
                    assets.answer_chain.invoke(
                        {"context": format_docs(docs), "question": query}
                    )
            except Exception:
                logger.warning("Warm-up failed for strategy '%s'", assets.strategy, exc_info=True)

    def evaluate(
        self,
        cases: Sequence[EvaluationCase],
        include_generation: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rows: List[Dict[str, Any]] = []

        for strategy, assets in self.strategy_assets.items():
            logger.info("Evaluating strategy '%s' over %d cases", strategy, len(cases))
            for idx, case in enumerate(cases):
                retrieval_start = time.perf_counter()
                evidence = assets.retriever.invoke(case.query)
                evidence = _backfill_evidence_sources(
                    evidence=evidence,
                    source_lookup_by_text=assets.source_lookup_by_text,
                )
                retrieval_latency = time.perf_counter() - retrieval_start

                answer = ""
                answer_length = 0
                generation_latency = 0.0

                if include_generation:
                    if assets.answer_chain is None:
                        raise ValueError(
                            f"Generation requested for strategy '{strategy}', but no LLM was configured."
                        )
                    generation_start = time.perf_counter()
                    answer = assets.answer_chain.invoke(
                        {"context": format_docs(evidence), "question": case.query}
                    )
                    generation_latency = time.perf_counter() - generation_start
                    answer_length = len(answer)

                rows.append(
                    _score_case(
                        strategy=strategy,
                        query_idx=idx,
                        case=case,
                        evidence=evidence[: self.top_k],
                        retrieval_latency=retrieval_latency,
                        generation_latency=generation_latency,
                        answer_length=answer_length,
                    )
                )

        results = pd.DataFrame(rows)
        summary = _summarise_results(results)
        return results, summary


def _open_qdrant_client():
    from qdrant_client import QdrantClient

    if QDRANT_MODE == "local":
        logger.info("Opening local Qdrant client at '%s'", VECTOR_DIR)
        return QdrantClient(path=str(VECTOR_DIR))

    logger.info("Opening server Qdrant client at '%s'", QDRANT_URL)
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)


def _strategy_chunk_paths(strategy: str) -> Tuple[Path, Optional[Path]]:
    data_dir = _PROJECT_ROOT / "data"
    mapping = {
        "semantic": (data_dir / "chunks_semantic.jsonl", None),
        "fixed": (data_dir / "chunks_fixed.jsonl", None),
        "sliding": (data_dir / "chunks_sliding.jsonl", None),
        "parent_child": (
            data_dir / "chunks_parent_child.jsonl",
            data_dir / "chunks_parent_child_parents.jsonl",
        ),
        "late": (data_dir / "chunks_late.jsonl", None),
    }
    return mapping[strategy]


def _is_property_focused_source(source: str) -> bool:
    """Keep benchmark retrieval focused on property/support pages, not blog/news noise."""
    normalized = _normalize_source(source)
    if not normalized:
        return False

    allow_markers = (
        "/land/",
        "/house/",
        "/apartment/",
        "/portfolio-property/",
        "/commercial",
        "/upcoming-project",
        "/contact-us/",
        "/services/",
        "/about-us/",
        "/sell-your-land/",
    )
    return any(marker in normalized for marker in allow_markers)


def _build_strategy_assets(
    strategy: str,
    qdrant_client: Any,
    llm: Any,
    top_k: int,
    reranker_top_n: int,
    reranker_device: str,
    embedding_device: Optional[str],
) -> StrategyAssets:
    chunk_path, parent_path = _strategy_chunk_paths(strategy)
    records = _load_jsonl(chunk_path)
    docs = [_record_to_document(record) for record in records]

    retrieval_docs = [
        doc
        for doc in docs
        if _is_property_focused_source(_extract_source_from_metadata(doc.metadata))
    ]
    if not retrieval_docs:
        retrieval_docs = docs

    collection_name = QDRANT_COLLECTIONS[strategy]
    config = HybridRetrieverConfig(
        collection_name=collection_name,
        qdrant_client=qdrant_client,
        reranker_top_n=reranker_top_n,
        reranker_device=reranker_device,
        embedding_device=embedding_device,
    )

    base_retriever = build_hybrid_retriever(
        documents=retrieval_docs,
        collection_name=collection_name,
        config=config,
    )

    parent_docs_by_id: Dict[str, LCDocument] = {}
    retriever = base_retriever

    if strategy == "parent_child":
        if parent_path is None:
            raise ValueError("Parent-child strategy requires a parent chunk file.")
        parent_records = _load_jsonl(parent_path)
        parent_docs = [_record_to_document(record) for record in parent_records]
        parent_docs_by_id = {
            doc.metadata["parent_id"]: doc
            for doc in parent_docs
            if doc.metadata.get("parent_id")
        }
        retriever = ParentChildRetriever(
            base_retriever=base_retriever,
            parent_docs_by_id=parent_docs_by_id,
            top_k=top_k,
        )
    elif strategy == "late":
        retriever = LateChunkRetriever(base_retriever=base_retriever, top_k=top_k)

    answer_chain = build_answer_chain(llm) if llm is not None else None
    source_lookup_by_text = _build_source_lookup_by_text(retrieval_docs)

    return StrategyAssets(
        strategy=strategy,
        collection_name=collection_name,
        docs=retrieval_docs,
        retriever=retriever,
        answer_chain=answer_chain,
        parent_docs_by_id=parent_docs_by_id,
        source_lookup_by_text=source_lookup_by_text,
    )


def load_benchmark_cases(path: Path = _DEFAULT_BENCHMARK_FILE) -> List[EvaluationCase]:
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}

    cases: List[EvaluationCase] = []
    for item in payload.get("cases", []):
        patterns = tuple(item.get("relevant_source_patterns", []))
        if not item.get("query") or not patterns:
            raise ValueError(
                f"Each benchmark case needs 'query' and 'relevant_source_patterns': {item}"
            )
        cases.append(
            EvaluationCase(
                query=item["query"],
                relevant_source_patterns=patterns,
                notes=item.get("notes", ""),
            )
        )
    return cases


def _score_case(
    strategy: str,
    query_idx: int,
    case: EvaluationCase,
    evidence: Sequence[LCDocument],
    retrieval_latency: float,
    generation_latency: float,
    answer_length: int,
) -> Dict[str, Any]:
    judged = []
    matched_patterns: set[str] = set()

    for rank, doc in enumerate(evidence, start=1):
        source = _extract_source_from_metadata(doc.metadata)
        is_relevant = _source_matches(source, case.relevant_source_patterns)
        if is_relevant:
            normalized_source = _normalize_source(source)
            path_only = _path_only(source)
            for pattern in case.relevant_source_patterns:
                normalized_pattern = _normalize_source(pattern)
                if normalized_pattern and (
                    normalized_pattern in normalized_source
                    or normalized_pattern in path_only
                ):
                    matched_patterns.add(pattern)

        judged.append(
            {
                "rank": rank,
                "source": source,
                "is_relevant": is_relevant,
            }
        )

    relevance_flags = [item["is_relevant"] for item in judged]
    num_relevant = sum(relevance_flags)
    hit_at_k = 1.0 if num_relevant > 0 else 0.0
    precision_at_k = num_relevant / max(len(judged), 1)
    coverage_at_k = len(matched_patterns) / len(case.relevant_source_patterns)

    reciprocal_rank = 0.0
    dcg = 0.0
    ideal_hits = min(len(case.relevant_source_patterns), len(judged))
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    for item in judged:
        if item["is_relevant"] and reciprocal_rank == 0.0:
            reciprocal_rank = 1.0 / item["rank"]
        if item["is_relevant"]:
            dcg += 1.0 / math.log2(item["rank"] + 1)

    ndcg_at_k = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "strategy": strategy,
        "query_idx": query_idx,
        "query": case.query,
        # Required assignment-facing metrics
        "precision_at_5": round(precision_at_k, 3),
        "recall_at_5": round(coverage_at_k, 3),
        # Fairness note: answer relevance is proxied by judged ranking quality
        # instead of keyword overlap or LLM self-grading.
        "answer_relevance": round(ndcg_at_k, 3),
        "latency_s": round(retrieval_latency, 3),
        # Additional fair-eval metrics
        "hit_at_k": round(hit_at_k, 3),
        "precision_at_k": round(precision_at_k, 3),
        "coverage_at_k": round(coverage_at_k, 3),
        "mrr": round(reciprocal_rank, 3),
        "ndcg_at_k": round(ndcg_at_k, 3),
        "retrieval_latency_s": round(retrieval_latency, 3),
        "generation_latency_s": round(generation_latency, 3),
        "end_to_end_latency_s": round(retrieval_latency + generation_latency, 3),
        "num_docs": len(judged),
        "answer_length": answer_length,
        "matched_sources": " | ".join(item["source"] for item in judged if item["is_relevant"]),
        "matched_patterns": " | ".join(sorted(matched_patterns)),
    }


def _summarise_results(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby("strategy")
        .agg(
            avg_precision=("precision_at_5", "mean"),
            avg_recall=("recall_at_5", "mean"),
            avg_relevance=("answer_relevance", "mean"),
            avg_latency=("latency_s", "mean"),
            avg_hit_rate=("hit_at_k", "mean"),
            avg_coverage=("coverage_at_k", "mean"),
            avg_mrr=("mrr", "mean"),
            avg_ndcg=("ndcg_at_k", "mean"),
            avg_retrieval_latency=("retrieval_latency_s", "mean"),
            avg_end_to_end_latency=("end_to_end_latency_s", "mean"),
            avg_answer_len=("answer_length", "mean"),
        )
        .round(3)
        .sort_values(
            by=["avg_mrr", "avg_hit_rate", "avg_precision", "avg_retrieval_latency"],
            ascending=[False, False, False, True],
        )
    )


def save_results(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    output_csv: Path,
    output_summary_csv: Optional[Path] = None,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)

    if output_summary_csv is None:
        output_summary_csv = output_csv.with_name(output_csv.stem + "_summary.csv")
    summary.to_csv(output_summary_csv)


def recommend_strategy(summary: pd.DataFrame) -> Tuple[str, Dict[str, float]]:
    winner = summary.index[0]
    metrics = summary.iloc[0].to_dict()
    return winner, metrics


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run fair chunking evaluation.")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=_DEFAULT_BENCHMARK_FILE,
        help="YAML file with judged chunking benchmark cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "chunking_comparison.csv",
        help="Detailed CSV output path.",
    )
    parser.add_argument(
        "--include-generation",
        action="store_true",
        help="Run answer generation as well as retrieval.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for smoke tests.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cases = load_benchmark_cases(args.benchmark)
    if args.limit > 0:
        cases = cases[: args.limit]

    llm = get_chat_llm() if args.include_generation else None
    benchmark = FairChunkingBenchmarkService.build(llm=llm)
    if cases:
        benchmark.warm_up(cases[0].query)

    results, summary = benchmark.evaluate(cases=cases, include_generation=args.include_generation)
    save_results(results=results, summary=summary, output_csv=args.output)

    winner, metrics = recommend_strategy(summary)
    print("\nFair Chunking Evaluation")
    print("=" * 80)
    print(summary.to_string())
    print("=" * 80)
    print(f"Recommended: {winner}")
    print(
        "Reason: "
        f"MRR={metrics['avg_mrr']:.3f}, "
        f"Hit@K={metrics['avg_hit_rate']:.3f}, "
        f"Precision={metrics['avg_precision']:.3f}, "
        f"Retrieval Latency={metrics['avg_retrieval_latency']:.3f}s"
    )
    print(f"Saved detailed results to: {args.output}")
    return 0


__all__ = [
    "EvaluationCase",
    "FairChunkingBenchmarkService",
    "LateChunkRetriever",
    "ParentChildRetriever",
    "load_benchmark_cases",
    "recommend_strategy",
    "save_results",
]


if __name__ == "__main__":
    raise SystemExit(main())
