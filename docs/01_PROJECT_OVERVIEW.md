# Project Overview — Context Engineering RAG System

## What This Project Is

This is a **production-ready Retrieval-Augmented Generation (RAG) system** built following the **Zuu Crew AI Standard** architecture. It was designed to serve as a healthcare information assistant for Nawaloka Hospital (Sri Lanka), demonstrating enterprise-grade patterns that can be adapted to any domain.

The system crawls a target website, chunks the content using multiple strategies, indexes it into a vector store, and answers user questions using three distinct retrieval-generation approaches: **RAG**, **CAG** (Cache-Augmented Generation), and **CRAG** (Corrective RAG).

---

## Core Value Proposition

| Capability | What It Does |
|---|---|
| **Web Crawling** | Crawls any target website (supports both static HTML and JavaScript-rendered SPAs) |
| **5 Chunking Strategies** | Semantic, Fixed-Window, Sliding-Window, Parent-Child, Late Chunking — all configurable |
| **Standard RAG** | Retrieves relevant context from a vector store and generates grounded answers with citations |
| **CAG (Cache-Augmented Generation)** | Two-tier semantic cache (FAQs + History) for instant responses on known/similar questions |
| **CRAG (Corrective RAG)** | Self-corrects by expanding retrieval when initial confidence is low |
| **Multi-Provider LLM Support** | Access OpenAI, Anthropic, Google, Meta Llama, DeepSeek, Groq via OpenRouter unified API |
| **Production Configuration** | YAML-based config, secrets-only in `.env`, centralized config module |

---

## Technology Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **LLM Framework** | LangChain (modern LCEL — Runnables & `|` operator, NOT legacy chains) |
| **LLM Providers** | OpenRouter (unified), OpenAI, Anthropic, Google, Groq, DeepSeek |
| **Embeddings** | OpenAI `text-embedding-3-large` (3072 dims), HuggingFace `BAAI/bge-m3` |
| **Vector Store** | ChromaDB (persistent, embedded) |
| **Web Crawling** | Playwright (async, JS-rendered) + requests-based SimpleWebCrawler |
| **Text Processing** | tiktoken (token counting), markdownify (HTML→Markdown), BeautifulSoup |
| **Configuration** | PyYAML, python-dotenv, dataclasses |
| **Packaging** | pyproject.toml (modern setuptools) |
| **Notebooks** | Jupyter notebooks for interactive development and demos |

---

## Data Pipeline (End-to-End Flow)

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. CRAWL (01_crawl_nawaloka.ipynb)                                │
│     Website → SimpleWebCrawler/NawalokaWebCrawler                  │
│     Output: data/nawaloka_markdown/*.md + data/nawaloka_docs.jsonl │
│                                                                     │
│  2. CHUNK & INDEX (02_chunk_and_embed.ipynb)                       │
│     JSONL Corpus → 5 Chunking Strategies → JSONL Chunks           │
│     Chunks → Embeddings → ChromaDB Vector Store                    │
│     Output: data/chunks_*.jsonl + data/vectorstore/                │
│                                                                     │
│  3. QUERY & GENERATE (03_chat_with_web_demo.ipynb)                 │
│     User Query → Retriever → RAG/CAG/CRAG → Answer + Citations    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Three RAG Approaches

### 1. Standard RAG (RAGService)
```
Query → Retriever (top-k) → format_docs → Prompt Template → LLM → Answer
```
- Uses modern LangChain LCEL (`RunnableParallel`, `|` operator)
- Returns answer + evidence URLs + generation time

### 2. CAG — Cache-Augmented Generation (CAGService)
```
Query → Embed → Check FAQ Cache (semantic) → Check History Cache (semantic)
  → HIT: Return cached answer instantly (~0ms)
  → MISS: Run RAG → Cache result to History → Return answer
```
- **Two-tier cache**: Static FAQs (never expire) + Dynamic History (24h TTL)
- **Semantic matching**: Cosine similarity on embeddings catches paraphrased questions
- **Pre-warming**: Load FAQs from `config/faqs.yaml` and generate responses upfront

### 3. CRAG — Corrective RAG (CRAGService)
```
Query → Initial Retrieval (k=4) → Calculate Confidence
  → HIGH (≥0.6): Generate with initial docs
  → LOW (<0.6): Corrective Retrieval (k=8, expanded) → Generate with better docs
```
- Multi-factor confidence scoring (keyword overlap + content richness + strategy diversity)
- Automatic self-correction reduces hallucinations by 10-20%

---

## Key Design Decisions

1. **Modern LangChain LCEL**: Uses `RunnableParallel`, `RunnablePassthrough`, and the `|` pipe operator. No legacy chains (`RetrievalQA`, `create_stuff_documents_chain`).

2. **YAML Configuration**: All non-secret config in `config/config.yaml` and `config/models.yaml`. Secrets (API keys) only in `.env`.

3. **Factory Pattern for LLMs**: `get_chat_llm()` and `get_default_embeddings()` factory functions abstract away provider differences.

4. **Service-Oriented Design**: Each concern is a separate service class (`RAGService`, `CAGService`, `CRAGService`, `ChunkingService`).

5. **Domain-Driven 3-Layer Architecture**: Domain (models, utils, prompts) → Application (services, use cases) → Infrastructure (LLM providers, DB, API).

6. **Semantic Cache with NumPy**: CAG cache uses vectorized cosine similarity (NumPy dot product) for efficient matching — no external cache service needed.

---

## Who This Is For

- **Production deployment**: The architecture, configuration management, and error handling are production-ready
- **Educational reference**: Every file is documented with docstrings, inline comments, and design rationale
- **Template for new projects**: The `template.py` script generates the same folder structure for any new domain
