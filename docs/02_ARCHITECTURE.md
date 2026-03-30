# Architecture Deep Dive — Zuu Crew AI Standard

## Layered Architecture

This project follows a strict **3-layer service-oriented architecture** called the **Zuu Crew AI Standard**. Every module belongs to exactly one of these layers, and dependencies flow **inward** only (Infrastructure → Application → Domain).

```
┌─────────────────────────────────────────────────────────────────────────┐
│                              NOTEBOOKS                                  │
│  01_crawl_nawaloka.ipynb  │  02_chunk_and_embed.ipynb  │  03_chat...   │
│  (Orchestration layer — calls services, visualizes results)            │
└────────────────────────┬────────────────────────────────────────────────┘
                         │ imports
┌────────────────────────▼────────────────────────────────────────────────┐
│                        APPLICATION LAYER                                │
│  ┌──────────────────────┐ ┌──────────────────┐ ┌────────────────────┐  │
│  │ ingest_documents_svc │ │   chat_service   │ │ evaluation_service │  │
│  │  - chunkers.py       │ │  - rag_service   │ │  (future)          │  │
│  │  - simple_crawler.py │ │  - cag_cache     │ │                    │  │
│  │  - web_crawler.py    │ │  - cag_service   │ │                    │  │
│  │                      │ │  - crag_service  │ │                    │  │
│  └──────────┬───────────┘ └────────┬─────────┘ └────────────────────┘  │
└─────────────┼──────────────────────┼───────────────────────────────────┘
              │ uses                  │ uses
┌─────────────▼──────────────────────▼───────────────────────────────────┐
│                          DOMAIN LAYER                                   │
│  ┌────────────┐  ┌────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │  models.py │  │  utils.py  │  │   prompts/   │  │    tools/    │   │
│  │ Document   │  │ format_docs│  │ rag_templates│  │  (future)    │   │
│  │ Chunk      │  │ confidence │  │ SYSTEM_HEADER│  │              │   │
│  │ Evidence   │  │ citations  │  │ build_prompt │  │              │   │
│  │ RAGQuery   │  │ truncate   │  │              │  │              │   │
│  │ RAGResponse│  │            │  │              │  │              │   │
│  └────────────┘  └────────────┘  └──────────────┘  └──────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
              │ used by
┌─────────────▼──────────────────────────────────────────────────────────┐
│                       INFRASTRUCTURE LAYER                              │
│  ┌──────────────────┐  ┌─────────┐  ┌──────────┐  ┌──────────────┐   │
│  │  llm_providers/  │  │   db/   │  │   api/   │  │  monitoring/ │   │
│  │  - llm_services  │  │ (future)│  │ (future) │  │  (future)    │   │
│  │  - embeddings    │  │         │  │          │  │              │   │
│  └──────────────────┘  └─────────┘  └──────────┘  └──────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
              │ calls
┌─────────────▼──────────────────────────────────────────────────────────┐
│                      EXTERNAL SERVICES                                  │
│  OpenRouter API  │  OpenAI API  │  ChromaDB  │  Target Website         │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Layer Responsibilities

### 1. Domain Layer (`src/context_engineering/domain/`)

**Purpose**: Core business logic, models, and utilities. Has ZERO external dependencies (no LangChain, no API calls).

| Module | Responsibility |
|---|---|
| `models.py` | Dataclasses: `Document`, `Chunk`, `Evidence`, `RAGQuery`, `RAGResponse` |
| `utils.py` | Pure functions: `format_docs()`, `calculate_confidence()`, `extract_citations()`, `truncate_text()` |
| `prompts/rag_templates.py` | Prompt templates: `RAG_TEMPLATE`, `SYSTEM_HEADER`, `build_rag_prompt()`, `build_system_message()` |
| `tools/__init__.py` | Placeholder for custom LangChain tools (future) |

**Key Design Rules**:
- Domain models use Python `dataclasses` (not Pydantic) for simplicity
- `Document` and `Chunk` have validation in `__post_init__`
- `format_docs()` accepts LangChain `Document` objects and returns a formatted string
- `calculate_confidence()` is a multi-factor heuristic (keyword overlap 50%, content richness 30%, strategy diversity 20%)
- Prompt templates use `{context}` and `{question}` placeholders compatible with LangChain `ChatPromptTemplate.from_template()`

---

### 2. Application Layer (`src/context_engineering/application/`)

**Purpose**: Service classes that orchestrate business logic. Uses Domain layer objects and Infrastructure layer providers.

#### ingest_documents_service/

| Module | Responsibility |
|---|---|
| `chunkers.py` | 5 chunking strategies + `ChunkingService` unified class |
| `simple_crawler.py` | `SimpleWebCrawler` — synchronous, requests-based, works on Windows/Jupyter |
| `web_crawler.py` | `NawalokaWebCrawler` — async Playwright-based, handles JS-rendered SPAs |

**Chunking Strategy Details**:

| Strategy | Function | Input | Output | Key Config |
|---|---|---|---|---|
| Semantic | `semantic_chunk()` | Documents | Chunks split by markdown headings | `SEMANTIC_MAX_CHUNK_SIZE=1000`, `SEMANTIC_MIN_CHUNK_SIZE=200` |
| Fixed-Window | `fixed_chunk()` | Documents | Uniform chunks with overlap | `FIXED_CHUNK_SIZE=800`, `FIXED_CHUNK_OVERLAP=100` |
| Sliding-Window | `sliding_chunk()` | Documents | Overlapping windows | `SLIDING_WINDOW_SIZE=512`, `SLIDING_STRIDE_SIZE=256` |
| Parent-Child | `parent_child_chunk()` | Documents | `(children, parents)` tuple | `PARENT_CHUNK_SIZE=1200`, `CHILD_CHUNK_SIZE=250` |
| Late Chunking | `late_chunk_index()` + `late_chunk_split()` | Documents | Large base passages (split at query time) | `LATE_CHUNK_BASE_SIZE=1000`, `LATE_CHUNK_SPLIT_SIZE=300` |

**Token Counting**: All chunkers use `tiktoken` for accurate token counting with a `~4 chars/token` approximation for character-based splitters.

#### chat_service/

| Module | Class | Responsibility |
|---|---|---|
| `rag_service.py` | `RAGService` | Standard RAG with LCEL chain. Methods: `generate()`, `stream()`, `batch()` |
| `cag_cache.py` | `CAGCache` | Semantic similarity cache with FAQ + History tiers. Uses NumPy vectorized cosine similarity. |
| `cag_service.py` | `CAGService` | Wraps RAGService with cache layer. Methods: `generate()`, `load_faqs()`, `warm_faqs()`, `warm_cache()` |
| `crag_service.py` | `CRAGService` | Self-correcting RAG. Methods: `generate()`, `batch_generate()`, `analyze_confidence()` |

**RAG Chain (LCEL)**:
```python
rag_chain = (
    RunnableParallel(
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
    )
    | rag_prompt
    | llm
    | StrOutputParser()
)
```

**CAG Cache Architecture**:
```
CAGCache
├── faq_cache (Dict[str, Any])           # Static FAQs, never expire
│   ├── key → {query, embedding, answer, evidence_urls, has_response, is_faq, timestamp}
│   └── Stored in: data/cag_cache/cag_faqs.pkl
├── history_cache (Dict[str, Any])       # Dynamic queries, 24h TTL
│   ├── key → {query, embedding, answer, evidence_urls, timestamp}
│   └── Stored in: data/cag_cache/cag_history.pkl
├── _faq_embedding_matrix (np.ndarray)   # Vectorized for fast similarity
└── _history_embedding_matrix (np.ndarray)
```

**Similarity Matching**:
```python
# Vectorized cosine similarity (single NumPy operation)
query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
cache_norms = embedding_matrix / (np.linalg.norm(embedding_matrix, axis=1, keepdims=True) + 1e-10)
similarities = np.dot(cache_norms, query_norm)
```

**CRAG Confidence Scoring**:
```python
confidence = (
    0.5 * keyword_overlap_score +   # How many query words appear in docs
    0.3 * content_richness_score +   # Average doc length / 500
    0.2 * strategy_diversity_score   # Number of unique strategies / 3
)
```

#### evaluation_service/
- Placeholder for future evaluation metrics (RAGAS, accuracy, latency benchmarks)

---

### 3. Infrastructure Layer (`src/context_engineering/infrastructure/`)

**Purpose**: External service integrations. Wraps third-party APIs behind factory functions.

#### llm_providers/

| Module | Function | Responsibility |
|---|---|---|
| `llm_services.py` | `get_chat_llm()` | Factory for chat LLMs. Supports OpenRouter (unified), OpenAI, Anthropic, Google, Groq, DeepSeek |
| `llm_services.py` | `get_reasoning_llm()` | Shortcut for reasoning-tier models (o3-mini, DeepSeek R1) |
| `llm_services.py` | `get_strong_llm()` | Shortcut for high-capability models (GPT-4o, Claude 3.5 Sonnet) |
| `embeddings.py` | `get_default_embeddings()` | Factory for embedding models. Strips provider prefix for bare model names. |
| `embeddings.py` | `get_small_embeddings()` | Shortcut for smaller/cheaper embeddings (1536 dims) |

**Factory Pattern**:
```python
# All these work:
llm = get_chat_llm()                                    # Default from config
llm = get_chat_llm(model="anthropic/claude-3-5-sonnet") # Specific model
llm = get_chat_llm(tier="strong")                       # By tier
llm = get_chat_llm(provider="openai")                   # Direct provider
```

**OpenRouter Integration**: Uses `ChatOpenAI` with custom `openai_api_base` pointed at OpenRouter, plus `HTTP-Referer` and `X-Title` headers.

#### Placeholder directories:
- `db/` — Future database integrations (PostgreSQL, Redis)
- `api/` — Future API endpoints (FastAPI)
- `monitoring/` — Future logging/metrics (Prometheus, structured logging)

---

## Configuration Architecture

### Hierarchy
```
.env                          # SECRETS ONLY (API keys)
  ↓ os.getenv()
config/config.yaml            # App behavior config (YAML)
config/models.yaml            # Model definitions (YAML)
config/faqs.yaml              # Known FAQ questions (YAML)
  ↓ _load_yaml()
src/context_engineering/config.py   # SINGLE SOURCE OF TRUTH (Python constants)
  ↓ imports
All modules import from config.py
```

### config.py Responsibilities:
1. Load YAML files from `config/` directory
2. Export constants (e.g., `FIXED_CHUNK_SIZE = 800`, `TOP_K_RESULTS = 4`)
3. Provide helper functions: `get_chat_model()`, `get_embedding_model()`, `get_api_key()`, `validate()`, `dump()`
4. Maintain backward compatibility with legacy names (`OPENAI_CHAT_MODEL = CHAT_MODEL`)

### Key Config Constants:

```python
# Provider
PROVIDER = "groq"                     # Default LLM provider
MODEL_TIER = "strong"                 # Model capability tier
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Chunking
FIXED_CHUNK_SIZE = 800               # tokens
FIXED_CHUNK_OVERLAP = 100            # tokens
SEMANTIC_MAX_CHUNK_SIZE = 1000       # tokens
SLIDING_WINDOW_SIZE = 512            # tokens
PARENT_CHUNK_SIZE = 1200             # tokens
CHILD_CHUNK_SIZE = 250               # tokens

# Retrieval
TOP_K_RESULTS = 4
SIMILARITY_THRESHOLD = 0.7

# CAG
CAG_SIMILARITY_THRESHOLD = 0.90      # Cosine similarity for cache hits
CAG_HISTORY_TTL_HOURS = 24           # History cache expiration

# CRAG
CRAG_CONFIDENCE_THRESHOLD = 0.6      # Below this → corrective retrieval
CRAG_EXPANDED_K = 8                  # Expanded retrieval count
```

---

## Design Patterns Used

| Pattern | Where | Why |
|---|---|---|
| **Factory** | `get_chat_llm()`, `get_default_embeddings()` | Abstracts provider differences behind a single interface |
| **Service** | `RAGService`, `CAGService`, `CRAGService`, `ChunkingService` | Encapsulates complex workflows into reusable classes |
| **Strategy** | `ChunkingService.strategies` dict | Swap chunking algorithms at runtime via string parameter |
| **Cache-Aside** | `CAGService.generate()` | Check cache → miss → compute → store |
| **Decorator/Wrapper** | `CAGService` wraps `RAGService` | Adds caching around existing RAG without modifying it |
| **Template Method** | Prompt templates with `{context}` and `{question}` | Standardized prompt structure with variable slots |
| **Builder** | `build_rag_chain()` | Constructs LCEL chain step by step |

---

## Module Dependency Graph

```
config.py ←── ALL modules import from here
    │
    ├── domain/models.py ←── Pure dataclasses (no external deps)
    ├── domain/utils.py ←── Pure functions (regex, math)
    ├── domain/prompts/rag_templates.py ←── Template strings
    │
    ├── infrastructure/llm_providers/llm_services.py
    │       Uses: langchain_openai.ChatOpenAI, config.py
    ├── infrastructure/llm_providers/embeddings.py
    │       Uses: langchain_openai.OpenAIEmbeddings, config.py
    │
    ├── application/ingest_documents_service/chunkers.py
    │       Uses: tiktoken, langchain_text_splitters, domain/models, config.py
    ├── application/ingest_documents_service/simple_crawler.py
    │       Uses: requests, beautifulsoup4, markdownify
    ├── application/ingest_documents_service/web_crawler.py
    │       Uses: playwright, beautifulsoup4, markdownify
    │
    ├── application/chat_service/rag_service.py
    │       Uses: langchain_core.*, domain/prompts, domain/utils, config.py
    ├── application/chat_service/cag_cache.py
    │       Uses: numpy, pickle, hashlib (no LangChain)
    ├── application/chat_service/cag_service.py
    │       Uses: cag_cache, rag_service
    └── application/chat_service/crag_service.py
            Uses: langchain_core.*, domain/prompts, domain/utils, config.py
```

---

## Error Handling Strategy

- **Configuration validation**: `config.validate()` checks API keys and creates directories
- **Document models**: `__post_init__` raises `ValueError` for empty URL/content
- **Chunk models**: `__post_init__` validates strategy is one of ["semantic", "fixed", "sliding"]
- **Crawlers**: Try/except around HTTP requests, graceful skip on 404s
- **CAG Cache**: Graceful fallback on corrupt pickle files (returns empty dict)
- **Services**: All `generate()` methods track timing via `time.time()` / `time.perf_counter()`
