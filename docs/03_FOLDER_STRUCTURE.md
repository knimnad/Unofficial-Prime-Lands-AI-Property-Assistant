# Folder Structure — Complete File Map

## Root Level

```
project_root/
│
├── pyproject.toml                    # Modern Python packaging (setuptools build backend)
├── requirements.txt                  # Pinned dependencies with inline comments
├── template.py                       # Project generator script (creates this structure)
├── README.md                         # Main documentation
├── .env                              # SECRETS ONLY — API keys (git-ignored)
├── .env.example                      # Template for .env (safe to commit)
│
├── config/                           # YAML configuration files
│   ├── config.yaml                   # App behavior (provider, chunking, retrieval, paths, etc.)
│   ├── models.yaml                   # LLM model definitions per provider and tier
│   └── faqs.yaml                     # Known FAQ questions for CAG pre-warming
│
├── data/                             # Data artifacts (git-ignored except examples)
│   ├── nawaloka_docs.jsonl           # Consolidated crawl corpus (one JSON per line)
│   ├── chunks_semantic.jsonl         # Semantic chunking output
│   ├── chunks_fixed.jsonl            # Fixed-window chunking output
│   ├── chunks_sliding.jsonl          # Sliding-window chunking output
│   ├── nawaloka_markdown/            # Crawled pages as individual Markdown files
│   │   ├── 000_homepage.md
│   │   ├── 001_channeling.md
│   │   ├── ...                       # ~40 files, numbered by crawl order
│   │   └── 040_homepage.md
│   ├── vectorstore/                  # ChromaDB persistent vector store
│   │   ├── chroma.sqlite3            # SQLite metadata storage
│   │   └── <uuid>/                   # Embedding data shards
│   └── cag_cache/                    # CAG semantic cache files
│       ├── cag_faqs.pkl              # Pickled FAQ cache (embeddings + responses)
│       └── cag_history.pkl           # Pickled history cache (24h TTL)
│
├── notebooks/                        # Jupyter notebooks (executable, ordered pipeline)
│   ├── 01_crawl_nawaloka.ipynb       # Step 1: Web crawling
│   ├── 02_chunk_and_embed.ipynb      # Step 2: Chunking + vector indexing
│   └── 03_chat_with_web_demo.ipynb   # Step 3: RAG + CAG + CRAG demo
│
├── src/                              # Source code root
│   └── context_engineering/          # Main Python package
│       ├── __init__.py               # Package exports (all public symbols)
│       ├── config.py                 # Configuration loader (YAML → Python constants)
│       │
│       ├── domain/                   # DOMAIN LAYER (pure business logic)
│       │   ├── __init__.py           # Exports: Document, Chunk, Evidence, RAGQuery, RAGResponse, utils
│       │   ├── models.py             # Dataclass models
│       │   ├── utils.py              # Pure helper functions
│       │   ├── prompts/              # Prompt templates
│       │   │   ├── __init__.py       # Exports all template symbols
│       │   │   └── rag_templates.py  # RAG_TEMPLATE, SYSTEM_HEADER, build functions
│       │   └── tools/                # Custom LangChain tools (placeholder)
│       │       └── __init__.py
│       │
│       ├── application/              # APPLICATION LAYER (service orchestration)
│       │   ├── __init__.py           # Exports: ChunkingService, RAGService, CAGService, etc.
│       │   ├── ingest_documents_service/
│       │   │   ├── __init__.py       # Exports all chunkers + crawlers
│       │   │   ├── chunkers.py       # 5 chunking strategies + ChunkingService class
│       │   │   ├── simple_crawler.py # SimpleWebCrawler (requests, sync)
│       │   │   └── web_crawler.py    # NawalokaWebCrawler (Playwright, async)
│       │   ├── chat_service/
│       │   │   ├── __init__.py       # Exports: RAGService, CAGService, CRAGService, CAGCache
│       │   │   ├── rag_service.py    # RAGService + build_rag_chain()
│       │   │   ├── cag_cache.py      # CAGCache (semantic similarity, FAQ + history)
│       │   │   ├── cag_service.py    # CAGService (wraps RAG with caching)
│       │   │   └── crag_service.py   # CRAGService (confidence + corrective retrieval)
│       │   └── evaluation_service/
│       │       └── __init__.py       # Placeholder for metrics
│       │
│       └── infrastructure/           # INFRASTRUCTURE LAYER (external integrations)
│           ├── __init__.py           # Exports: get_chat_llm, get_default_embeddings
│           ├── llm_providers/
│           │   ├── __init__.py       # Exports all LLM + embedding factory functions
│           │   ├── llm_services.py   # get_chat_llm(), get_reasoning_llm(), get_strong_llm()
│           │   └── embeddings.py     # get_default_embeddings(), get_small_embeddings()
│           ├── db/
│           │   └── __init__.py       # Placeholder for database integrations
│           ├── api/
│           │   └── __init__.py       # Placeholder for REST API endpoints
│           └── monitoring/
│               └── __init__.py       # Placeholder for logging/metrics
│
└── docs/                             # Documentation (you are reading these)
    ├── 01_PROJECT_OVERVIEW.md
    ├── 02_ARCHITECTURE.md
    ├── 03_FOLDER_STRUCTURE.md        # ← This file
    ├── 04_CODEBASE_GUIDE.md
    └── 05_AGENT_INSTRUCTIONS.md
```

---

## File-by-File Purpose

### Root Files

| File | Purpose | Notes |
|---|---|---|
| `pyproject.toml` | Modern Python packaging config | Uses setuptools build backend, defines all dependencies, optional extras (`[jupyter]`, `[dev]`, `[all]`) |
| `requirements.txt` | Flat dependency list | Each line has version pin + inline comment explaining the package |
| `template.py` | Project generator | Running `python template.py --name my_project` creates the full folder structure |
| `README.md` | Primary documentation | Architecture, features, quickstart, configuration, troubleshooting |
| `.env` | Secret storage | API keys ONLY. Never committed to git. |
| `.env.example` | Template for `.env` | Lists required env vars without actual values |

### Config Files

| File | Purpose | Loaded By |
|---|---|---|
| `config/config.yaml` | App behavior settings | `config.py` → `_load_yaml("config.yaml")` |
| `config/models.yaml` | Per-provider model names | `config.py` → `_load_yaml("models.yaml")` |
| `config/faqs.yaml` | FAQ questions by category | `config.py` → `load_faqs()` → flattened list |

### Source Code Modules

| Module | Lines | Key Classes/Functions | External Deps |
|---|---|---|---|
| `__init__.py` (root) | ~110 | Package exports | All internal modules |
| `config.py` | ~250 | Constants, `validate()`, `dump()`, `get_api_key()`, `get_chat_model()` | `yaml`, `os`, `pathlib` |
| `domain/models.py` | ~105 | `Document`, `Chunk`, `Evidence`, `RAGQuery`, `RAGResponse` | None (dataclasses) |
| `domain/utils.py` | ~100 | `format_docs()`, `calculate_confidence()`, `extract_citations()`, `truncate_text()` | `re` |
| `domain/prompts/rag_templates.py` | ~110 | `RAG_TEMPLATE`, `SYSTEM_HEADER`, `build_rag_prompt()`, `build_system_message()` | None |
| `application/ingest_documents_service/chunkers.py` | ~540 | `semantic_chunk()`, `fixed_chunk()`, `sliding_chunk()`, `parent_child_chunk()`, `late_chunk_index()`, `late_chunk_split()`, `ChunkingService` | `tiktoken`, `langchain_text_splitters` |
| `application/ingest_documents_service/simple_crawler.py` | ~150 | `SimpleWebCrawler` | `requests`, `beautifulsoup4`, `markdownify` |
| `application/ingest_documents_service/web_crawler.py` | ~220 | `NawalokaWebCrawler` | `playwright`, `beautifulsoup4`, `markdownify` |
| `application/chat_service/rag_service.py` | ~170 | `build_rag_chain()`, `RAGService` | `langchain_core` |
| `application/chat_service/cag_cache.py` | ~380 | `CAGCache` | `numpy`, `pickle`, `hashlib` |
| `application/chat_service/cag_service.py` | ~250 | `CAGService` | `cag_cache`, `rag_service` |
| `application/chat_service/crag_service.py` | ~200 | `CRAGService` | `langchain_core` |
| `infrastructure/llm_providers/llm_services.py` | ~130 | `get_chat_llm()`, `get_reasoning_llm()`, `get_strong_llm()` | `langchain_openai` |
| `infrastructure/llm_providers/embeddings.py` | ~100 | `get_default_embeddings()`, `get_small_embeddings()` | `langchain_openai` |

### Notebooks

| Notebook | Purpose | Key Operations |
|---|---|---|
| `01_crawl_nawaloka.ipynb` | Web crawling | Seed URLs → BFS crawl → Markdown files + JSONL corpus |
| `02_chunk_and_embed.ipynb` | Chunking + indexing | Load JSONL → 3 chunking strategies → JSONL outputs → ChromaDB index |
| `03_chat_with_web_demo.ipynb` | RAG demonstration | Load vectorstore → Create RAGService/CAGService/CRAGService → Interactive Q&A |

---

## Import Chain Example

When a notebook imports `RAGService`:

```python
# In notebook:
from context_engineering.application.chat_service import RAGService

# This triggers:
# 1. context_engineering/__init__.py loads
# 2. context_engineering/config.py loads → reads config/config.yaml and config/models.yaml
# 3. context_engineering/domain/__init__.py loads → imports models.py, utils.py
# 4. context_engineering/application/__init__.py loads
# 5. context_engineering/application/chat_service/__init__.py loads
# 6. rag_service.py loads → imports from domain/prompts, domain/utils, config
```

---

## Creating a New Project from This Template

Use `template.py` to generate an identical structure:

```bash
python template.py --name my_new_project --level dev
```

This creates:
```
my_new_project/
├── src/my_new_project/
│   ├── __init__.py   (with package exports)
│   ├── config.py     (configuration constants)
│   ├── domain/       (models, utils, prompts)
│   ├── application/  (services)
│   └── infrastructure/ (LLM providers)
├── config/           (YAML files)
├── data/             (empty directories)
├── notebooks/        (empty)
└── pyproject.toml    (packaging)
```
