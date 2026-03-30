# Unofficial Prime Lands AI Property Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C)](https://www.langchain.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C)](https://qdrant.tech/)
[![Hybrid Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20%2B%20RRF-blue)](#retrieval-design)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
Unofficial Prime Lands real estate intelligence platform built around crawling, multi-strategy chunking, hybrid retrieval, Retrieval-Augmented Generation, semantic caching, corrective retrieval, and benchmark-driven evaluation.

This repository is a full end-to-end context engineering project, not just a chatbot demo. It covers the complete pipeline from public website acquisition to chunking experiments, Qdrant indexing, hybrid retrieval, routed answer generation, and retrieval-focused benchmarking.

## Disclaimer

This is an unofficial engineering project based on publicly accessible Prime Lands website content. It is not affiliated with, endorsed by, or operated by Prime Lands.

## Executive Summary

This project implements a production-style retrieval system for Sri Lankan real estate discovery using:

- A Prime Lands-specific crawler with page-type-aware extraction and metadata capture
- Five chunking strategies for retrieval quality comparison
- A hybrid retriever that combines BM25 lexical search and Qdrant dense vector search
- Reciprocal Rank Fusion and cross-encoder reranking for improved retrieval precision
- Three answer-generation modes: RAG, CAG, and CRAG
- A Smart Router that decides whether to answer from cache, accept normal RAG, or trigger corrective retrieval
- A fair chunking benchmark based on source-level relevance judgments instead of weak keyword overlap
- Multi-provider LLM support through direct providers and OpenRouter-compatible APIs

## What This Repository Demonstrates

This repository is intended to show practical knowledge across:

- Retrieval system design
- Context engineering and chunking tradeoffs
- Hybrid search pipelines
- LangChain LCEL composition
- Local and API-based embedding backends
- Multi-provider LLM abstraction
- Evaluation design and benchmark fairness
- Web crawling, HTML cleanup, and corpus construction
- Notebook-first experimentation with reusable Python services

## Core Capabilities

### 1. Prime Lands-specific web crawling

Implemented in [web_crawler.py](src/context_engineering/application/ingest_documents_service/web_crawler.py) and orchestrated from [01_crawl_primelands.ipynb](notebooks/01_crawl_primelands.ipynb).

Key capabilities:

- Async Playwright crawler for JavaScript-rendered pages
- Internal-link normalization with pagination preservation
- Page-type-aware extraction for property pages, listings, news, and content pages
- Structured metadata extraction:
  - property ID
  - title
  - address
  - price
  - bedrooms
  - bathrooms
  - square footage
  - amenities
  - agent
- Media-aware extraction:
  - brochure URLs
  - map URLs
  - video URLs
  - floor-plan image URLs
  - image-text hints
- Noise suppression for headers, forms, overlays, navigation, and low-signal elements
- 404 filtering and minimum-content quality checks

Primary crawl outputs:

- `data/primelands_markdown/*.md`
- `data/primelands_corpus.jsonl`

### 2. Five chunking strategies

Implemented in [chunkers.py](src/context_engineering/application/ingest_documents_service/chunkers.py) and used in [02_chunk_and_embed.ipynb](notebooks/02_chunk_and_embed.ipynb).

Supported strategies:

1. `semantic`
2. `fixed`
3. `sliding`
4. `parent_child`
5. `late`

Why this matters:

- Chunking directly affects retrieval granularity, recall, redundancy, latency, and answer grounding.
- This repository does not assume one chunking strategy is universally best.
- Instead, it builds independent artifacts and evaluates them comparatively.

### 3. Hybrid retrieval stack

Implemented in [hybrid_retriever.py](src/context_engineering/application/chat_service/hybrid_retriever.py).

Retrieval pipeline:

```text
User Query
  -> BM25 sparse retrieval
  -> Qdrant dense retrieval
  -> Reciprocal Rank Fusion (RRF)
  -> Cross-encoder reranking
  -> Top-k evidence to generator
```

Technical details:

- Sparse retrieval: BM25
- Dense retrieval: Qdrant vector search
- Dense embeddings: local `Qwen/Qwen3-Embedding-0.6B` by default
- Fusion: Reciprocal Rank Fusion
- Reranker: `BAAI/bge-reranker-v2-m3`
- Final evidence depth controlled by `retrieval.top_k` in [config.yaml](config/config.yaml)

This is significantly stronger than plain vector search because it combines lexical recall, semantic recall, and final relevance reranking.

### 4. Three generation modes

Implemented in:

- [rag_service.py](src/context_engineering/application/chat_service/rag_service.py)
- [cag_service.py](src/context_engineering/application/chat_service/cag_service.py)
- [crag_service.py](src/context_engineering/application/chat_service/crag_service.py)

#### RAG

Standard retrieval-augmented generation:

```text
query -> hybrid retriever -> evidence formatting -> prompt -> LLM -> answer
```

Features:

- Modern LangChain LCEL chain composition
- Evidence-aware answer generation
- Timing and metadata reporting
- Streaming and async methods

#### CAG

Cache-Augmented Generation:

```text
query -> semantic cache lookup
  -> cache hit: return cached answer
  -> cache miss: run RAG -> store result -> return answer
```

Features:

- FAQ cache and history cache
- Semantic similarity matching using embeddings
- TTL-based history behavior
- Faster responses on repeated or semantically similar queries

#### CRAG

Corrective RAG:

```text
query -> initial retrieval -> confidence scoring
  -> high confidence: accept result
  -> low confidence: expand retrieval and regenerate
```

Features:

- Confidence-driven retrieval correction
- Expanded retrieval depth on weak initial results
- Reduced reliance on a single retrieval pass

### 5. Smart routing

Implemented in [smart_router.py](src/context_engineering/application/chat_service/smart_router.py).

Routing logic:

```text
Query
  -> CAG cache check
     -> hit: return instantly
     -> miss: run RAG
         -> confidence high: accept RAG
         -> confidence low: trigger CRAG
```

This component demonstrates system-level orchestration instead of isolated service demos.

### 6. Benchmark-driven evaluation

Implemented in:

- [04_performance_arena.ipynb](notebooks/04_performance_arena.ipynb)
- [chunking.py](src/context_engineering/application/evaluation_service/chunking.py)
- [chunking_benchmark.yaml](config/chunking_benchmark.yaml)

Benchmarking includes:

- Chunking strategy comparison
- Retrieval latency measurement
- Retrieval quality metrics
- Fair source-level relevance judgments
- Strategy-aware evaluation for parent-child and late chunking

Important design improvement:

The fair chunking benchmark avoids two common evaluation mistakes:

- Reusing the same sparse BM25 corpus across all chunking strategies
- Judging relevance with weak keyword overlap instead of source-level relevance labels

Instead, this benchmark:

- builds BM25 from each strategy's own chunks
- preserves the dedicated Qdrant collection for each strategy
- hydrates parent context for parent-child retrieval
- performs query-time split evaluation for late chunking
- scores using judged `relevant_source_patterns`

## End-to-End Pipeline

### Stage 1: Crawl the website

Notebook: [01_crawl_primelands.ipynb](notebooks/01_crawl_primelands.ipynb)

Outputs:

- Markdown per page
- Consolidated JSONL corpus
- Property metadata extracted from page content

### Stage 2: Chunk and index

Notebook: [02_chunk_and_embed.ipynb](notebooks/02_chunk_and_embed.ipynb)

Outputs:

- `data/chunks_semantic.jsonl`
- `data/chunks_fixed.jsonl`
- `data/chunks_sliding.jsonl`
- `data/chunks_parent_child.jsonl`
- `data/chunks_parent_child_parents.jsonl`
- `data/chunks_late.jsonl`
- Qdrant collections under `data/vectorstore/`

### Stage 3: Query and compare generation modes

Notebook: [03_chat_with_web_demo.ipynb](notebooks/03_chat_with_web_demo.ipynb)

What happens:

- Build retrievers
- Initialize RAG, CAG, CRAG
- Initialize Smart Router
- Run interactive property questions against the indexed corpus

### Stage 4: Performance arena and benchmark analysis

Notebook: [04_performance_arena.ipynb](notebooks/04_performance_arena.ipynb)

What happens:

- Compare chunking strategies
- Measure retrieval quality and latency
- Analyze cache performance
- Analyze corrective retrieval behavior
- Export evaluation artifacts

## Architecture

The codebase follows a layered architecture centered around reusable services.

```text
notebooks/
  -> orchestration and experimentation

src/context_engineering/domain/
  -> pure models, prompts, and utility logic

src/context_engineering/application/
  -> crawl, chunking, retrieval, generation, evaluation services

src/context_engineering/infrastructure/
  -> LLM providers, embeddings, vector DB integrations
```

### Domain layer

Location: `src/context_engineering/domain/`

Responsibilities:

- dataclass models
- prompt templates
- formatting utilities
- confidence and citation helpers

### Application layer

Location: `src/context_engineering/application/`

Responsibilities:

- crawling services
- chunking services
- retrieval and generation services
- evaluation services

### Infrastructure layer

Location: `src/context_engineering/infrastructure/`

Responsibilities:

- LLM factories
- embedding factories
- Qdrant integration helpers
- extension points for API, DB, monitoring

## Technical Stack

### Core framework

- Python 3.10+
- LangChain
- LangChain Core
- LangChain Community

### Retrieval and vector search

- Qdrant
- BM25
- Reciprocal Rank Fusion
- Cross-encoder reranking with Sentence Transformers

### Embeddings

Default:

- `Qwen/Qwen3-Embedding-0.6B`
- local inference
- 1024-dimensional vectors

Optional API-based embedding backends:

- OpenRouter
- OpenAI
- Groq

### LLM providers

Configured in [models.yaml](config/models.yaml) and instantiated through [llm_services.py](src/context_engineering/infrastructure/llm_providers/llm_services.py).

Supported providers:

- Groq
- OpenRouter
- OpenAI
- Anthropic
- Google
- DeepSeek

### Crawling and parsing

- Playwright
- BeautifulSoup
- markdownify
- lxml

### Data and analysis

- pandas
- numpy
- matplotlib

## Retrieval Design

The retrieval stack is one of the strongest technical parts of this repository.

### Why hybrid retrieval was used

Real-estate search queries often contain:

- exact lexical constraints such as city names, unit types, amenities, and bedroom counts
- semantic intent such as "luxury", "family-friendly", "near schools", or "good investment"

Pure lexical search misses semantic variation. Pure dense search can miss exact business-critical terms. Hybrid retrieval combines both strengths.

### Retrieval stages

1. Build BM25 over strategy-specific chunks
2. Query Qdrant dense index
3. Fuse sparse and dense rankings with RRF
4. Re-rank candidate chunks with a cross-encoder
5. Send top evidence to the answer generator

### Why reranking was added

Initial retrieval often returns near-matches. The reranker scores the query-chunk pair directly, which improves final evidence quality before generation.

## Chunking Design

This repository explicitly studies chunking as an engineering variable rather than a preprocessing afterthought.

### Implemented strategies

#### Semantic chunking

- splits around markdown structure and headings
- tries to preserve topical coherence

#### Fixed chunking

- fixed-size windows with overlap
- simple and reproducible baseline

#### Sliding window chunking

- overlapping windows with fixed stride
- better local recall for boundary-sensitive content

#### Parent-child chunking

- small child chunks indexed for retrieval
- larger parent documents restored for generation
- attempts to balance retrieval precision and answer context richness

#### Late chunking

- larger passages indexed first
- query-time splitting around match regions
- preserves more context while still reducing irrelevant text during answer generation

## Evaluation Methodology

This repository includes both system behavior evaluation and chunking-specific benchmark logic.

### Fair chunking benchmark

The benchmark in [chunking.py](src/context_engineering/application/evaluation_service/chunking.py) evaluates chunking strategies using judged source patterns from [chunking_benchmark.yaml](config/chunking_benchmark.yaml).

Metrics included:

- `precision_at_5`
- `recall_at_5`
- `answer_relevance`
- `hit_at_k`
- `precision_at_k`
- `coverage_at_k`
- `mrr`
- `ndcg_at_k`
- retrieval latency
- generation latency
- end-to-end latency

### Why source-level judging is important

A weak benchmark can say a system is correct just because a keyword appears somewhere in the answer or retrieved text. This project improves that by checking whether returned evidence came from the right source families or URLs.

### Strategy-specific fairness handling

The benchmark also accounts for strategy behavior:

- parent-child retrieval is judged on hydrated parent context
- late chunking is judged on query-time chunk splits
- strategy-specific BM25 corpora prevent sparse-side leakage across strategies

## Configuration

All runtime behavior is driven through YAML and environment variables.

### Main config files

- [config.yaml](config/config.yaml): provider, chunking, retrieval, Qdrant, crawling, evaluation
- [models.yaml](config/models.yaml): model catalog by provider and capability tier
- [faqs.yaml](config/faqs.yaml): FAQ preload set for CAG
- [chunking_benchmark.yaml](config/chunking_benchmark.yaml): judged benchmark cases for chunking evaluation

### Configuration hierarchy

```text
.env                  -> secrets only
config/config.yaml    -> runtime settings
config/models.yaml    -> model mapping
config/faqs.yaml      -> FAQ warm cache data
config.py             -> single Python access layer for all modules
```

### Default runtime choices

At the time of this repository state:

- default chat provider: `groq`
- default embedding provider: `huggingface`
- default embedding model: `Qwen/Qwen3-Embedding-0.6B`
- default vector DB mode: local Qdrant
- default top-k after reranking: `4`

## Environment Variables

Create a `.env` file based on `.env.example`.

Common variables:

```env
OPENROUTER_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
GROQ_API_KEY=...
DEEPSEEK_API_KEY=...
QDRANT_API_KEY=...
```

You do not need every key. Only the provider you actually use must be configured.

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd mini_project_2
```

### 2. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Playwright browser runtime

```bash
python -m playwright install chromium
```

### 5. Create `.env`

Copy `.env.example` and fill the required provider keys.

### 6. Launch Jupyter

```bash
jupyter notebook
```

## Recommended Execution Order

Run the notebooks in this order:

1. [01_crawl_primelands.ipynb](notebooks/01_crawl_primelands.ipynb)
2. [02_chunk_and_embed.ipynb](notebooks/02_chunk_and_embed.ipynb)
3. [03_chat_with_web_demo.ipynb](notebooks/03_chat_with_web_demo.ipynb)
4. [04_performance_arena.ipynb](notebooks/04_performance_arena.ipynb)

This order reproduces the full pipeline from raw website to evaluated retrieval system.

## Generated Artifacts

The repository is designed to produce and reuse engineering artifacts across stages.

### Crawl artifacts

- `data/primelands_markdown/`
- `data/primelands_corpus.jsonl`

### Chunking artifacts

- `data/chunks_semantic.jsonl`
- `data/chunks_fixed.jsonl`
- `data/chunks_sliding.jsonl`
- `data/chunks_parent_child.jsonl`
- `data/chunks_parent_child_parents.jsonl`
- `data/chunks_late.jsonl`

### Vector artifacts

- `data/vectorstore/collection/primelands_*`

### Cache artifacts

- `data/cag_cache/cag_faqs.pkl`
- `data/cag_cache/cag_history.pkl`

### Evaluation artifacts

- `data/results/chunking_comparison.csv`
- `data/results/`

## Repository Structure

```text
config/
  config.yaml
  models.yaml
  faqs.yaml
  chunking_benchmark.yaml

data/
  primelands_markdown/
  primelands_corpus.jsonl
  chunks_*.jsonl
  vectorstore/
  cag_cache/
  results/

notebooks/
  01_crawl_primelands.ipynb
  02_chunk_and_embed.ipynb
  03_chat_with_web_demo.ipynb
  04_performance_arena.ipynb

src/context_engineering/
  config.py
  domain/
  application/
    ingest_documents_service/
    chat_service/
    evaluation_service/
  infrastructure/
    llm_providers/
    db/
    api/
    monitoring/
```

## Notable Engineering Decisions

### LangChain LCEL instead of legacy chain wrappers

The generation layer is built using modern runnable composition instead of outdated chain abstractions.

### Qdrant embedded local mode for development

The system can run locally without needing an external vector database deployment, while still preserving a path to server-mode Qdrant.

### Local embeddings as the default

Using local embeddings reduces API dependency and shows practical deployment flexibility.

### Multi-provider LLM abstraction

Provider differences are isolated behind factory functions so the rest of the system can stay provider-agnostic.

### Evaluation as a first-class concern

This repository does not stop at "it answers questions." It includes benchmark logic to compare chunking and retrieval decisions in a more defensible way.

## What I Built in This Project

From an engineering and portfolio perspective, this repository includes work across:

- website crawling and corpus creation
- metadata-aware content extraction
- multi-strategy chunking
- persistent vector indexing
- hybrid sparse+dense retrieval
- ranking fusion and reranking
- answer generation orchestration
- semantic cache design
- corrective retrieval logic
- multi-provider model abstraction
- notebook-based experimentation workflow
- benchmark design and retrieval evaluation
- YAML-driven system configuration

## Current Scope

Implemented:

- Prime Lands crawler
- corpus generation
- chunking and indexing pipeline
- Qdrant-based vector search
- BM25 lexical search
- hybrid retrieval
- RAG, CAG, CRAG
- Smart Router
- chunking benchmark and evaluation
- multi-provider LLM factory layer

Planned or scaffolded for extension:

- API layer
- monitoring integrations
- richer deployment packaging
- expanded automated tests

## Why This Project Matters

This repository demonstrates more than the ability to call an LLM. It shows end-to-end system thinking:

- how to acquire and clean domain data
- how to structure retrieval corpora
- how to compare chunking strategies
- how to combine sparse and dense retrieval
- how to route between fast, standard, and corrective answer paths
- how to benchmark system quality with more defensible evaluation logic

In short, this is a full context engineering and retrieval systems project focused on a real domain, real corpus, real indexing pipeline, and measurable retrieval tradeoffs.
