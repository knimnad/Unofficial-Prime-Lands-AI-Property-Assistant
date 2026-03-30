# Codebase Guide — Complete Code Reference

This document contains the actual implementation patterns, method signatures, data flows, and code excerpts for every module in the project. It is designed to give an LLM agent enough detail to reproduce or extend any part of the system.

---

## 1. Configuration System (`config.py`)

### How Config Loading Works

```python
# 1. YAML files are loaded at module import time
_CONFIG = _load_yaml("config.yaml")    # Main app config
_MODELS = _load_yaml("models.yaml")    # Model definitions

# 2. Values are extracted using a nested dict helper
def _get_nested(d: Dict, *keys, default=None):
    for key in keys:
        if isinstance(d, dict):
            d = d.get(key, default)
        else:
            return default
    return d if d is not None else default

# 3. Constants are exported as module-level variables
FIXED_CHUNK_SIZE = _get_nested(_CONFIG, "chunking", "fixed", "chunk_size", default=800)
```

### Key API Functions

```python
# Get model name for a provider/tier combo
get_chat_model(provider="groq", tier="strong") → "llama-3.1-70b-versatile"

# Get embedding model name
get_embedding_model(provider="openai", tier="default") → "text-embedding-3-large"

# Get API key from environment
get_api_key(provider="openrouter") → os.getenv("OPENROUTER_API_KEY")

# Load FAQ questions (flattened from YAML categories)
load_faqs() → ["What are the visiting hours?", "Where is Nawaloka?", ...]

# Validate config + create directories
validate()

# Print config for debugging
dump()
```

### Config YAML Structure (`config/config.yaml`)

```yaml
provider:
  default: groq          # LLM provider
  tier: strong           # Model tier
  openrouter_base_url: https://openrouter.ai/api/v1

llm:
  temperature: 0.0
  max_tokens: 2000
  streaming: false

chunking:
  fixed: { chunk_size: 800, chunk_overlap: 100 }
  semantic: { max_chunk_size: 1000, min_chunk_size: 200 }
  sliding: { window_size: 512, stride_size: 256 }
  parent_child: { parent_size: 1200, child_size: 250, child_overlap: 50 }
  late: { base_size: 1000, split_size: 300, context_window: 150 }

retrieval:
  top_k: 4
  similarity_threshold: 0.7

cag:
  similarity_threshold: 0.90
  history_ttl_hours: 24
  max_cache_size: 1000

crag:
  confidence_threshold: 0.6
  expanded_k: 8

paths:
  data_dir: data
  vector_dir: data/vectorstore
  markdown_dir: data/nawaloka_markdown
  cache_dir: data/cag_cache
```

### Models YAML Structure (`config/models.yaml`)

```yaml
openrouter:
  chat:
    general: openai/gpt-4o-mini
    strong: openai/gpt-4o
    reason: openai/o3-mini
  embedding:
    default: openai/text-embedding-3-large
    small: openai/text-embedding-3-small

groq:
  chat:
    general: llama-3.1-8b-instant
    strong: llama-3.1-70b-versatile
    reason: deepseek-r1-distill-llama-70b
  embedding:
    default: BAAI/bge-m3
    small: BAAI/bge-small-en-v1.5
```

### FAQs YAML Structure (`config/faqs.yaml`)

```yaml
general:
  - "What are the visiting hours at Nawaloka Hospital?"
  - "Where is Nawaloka Hospital located?"
  - "How do I contact Nawaloka Hospital?"

services:
  - "What services does Nawaloka Hospital provide?"
  - "What are the cardiology services at Nawaloka?"
  - "Does Nawaloka have an emergency department?"

appointments:
  - "How do I book an appointment at Nawaloka?"
  - "Can I book online?"

payments:
  - "What insurance does Nawaloka accept?"
  - "What are the payment options?"

international:
  - "Does Nawaloka treat international patients?"
```

---

## 2. Domain Layer

### models.py — Data Models

All models are Python `dataclasses`. Key validations happen in `__post_init__`.

```python
@dataclass
class Document:
    url: str                                    # Source URL (required, non-empty)
    title: str                                  # Page title
    content: str                                # Full text (required, non-empty)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    text: str                                   # Chunk content
    strategy: str                               # Must be "semantic"|"fixed"|"sliding"
    chunk_index: int                            # Position in document
    url: str                                    # Source URL
    title: str                                  # Source title
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Evidence:
    url: str
    title: str
    quote: str                                  # First ~400 chars
    strategy: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RAGQuery:
    query: str
    k: int = 4
    confidence_threshold: float = 0.6
    use_cache: bool = True

@dataclass
class RAGResponse:
    answer: str
    evidence: list[Evidence]
    confidence: Optional[float] = None
    cache_hit: bool = False
    generation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### utils.py — Helper Functions

```python
def format_docs(docs: list) -> str:
    """Format LangChain Documents into context string.
    Each doc becomes:
      [Source 1: URL]
      Title: ...
      Content: (first 500 chars)
      ---
    """

def calculate_confidence(docs: list, query: str) -> float:
    """Multi-factor confidence: 0.5*keyword + 0.3*richness + 0.2*diversity → 0.0-1.0"""

def extract_citations(text: str) -> List[str]:
    """Extract URLs from [URL] patterns in generated text."""

def truncate_text(text: str, max_length: int = 400) -> str:
    """Truncate at word boundary, add '...'"""
```

### prompts/rag_templates.py — Prompt Templates

```python
RAG_TEMPLATE = """You are an AI information assistant for Nawaloka Hospital in Sri Lanka.

YOUR ROLE:
- Provide accurate information about hospital services, facilities, and departments

GROUNDING RULES (CRITICAL):
- Use ONLY the information in the CONTEXT below
- Cite sources inline as [URL] from the context
- If information is missing, explicitly state what's not available
- Never provide medical diagnoses or treatment recommendations

RESPONSE FORMAT:
1. **Key Facts**: 2-4 bullet points from context
2. **Answer**: Concise answer with inline [URL] citations
3. **Contact**: Suggest calling +94 11 544 4444 for specific questions

CONTEXT:
{context}

QUESTION: {question}

Provide your response following the format above."""

SYSTEM_HEADER = """You are a helpful AI assistant specializing in healthcare information.
...(guidelines for citations, safety, medical disclaimers)..."""

# Helper functions
build_rag_prompt(context: str, question: str) → str   # Fills RAG_TEMPLATE
build_system_message() → str                            # Returns SYSTEM_HEADER
```

---

## 3. Application Layer

### chunkers.py — 5 Chunking Strategies

**Token counting utility**:
```python
def count_tokens(text: str, model: str = "gpt-4") -> int:
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))
```

**Strategy 1 — Semantic Chunking** (`semantic_chunk`):
```python
# Uses MarkdownHeaderTextSplitter for h1/h2/h3
# If section > SEMANTIC_MAX_CHUNK_SIZE tokens → RecursiveCharacterTextSplitter fallback
# Skips sections < SEMANTIC_MIN_CHUNK_SIZE chars
# Output fields: url, title, text, strategy="semantic", chunk_index, heading
```

**Strategy 2 — Fixed-Window** (`fixed_chunk`):
```python
# RecursiveCharacterTextSplitter with chunk_size=FIXED_CHUNK_SIZE*4 chars
# Separators: ["\n\n", "\n", ". ", " ", ""]
# Output fields: url, title, text, strategy="fixed", chunk_index, token_count, overlap_tokens
```

**Strategy 3 — Sliding-Window** (`sliding_chunk`):
```python
# Manual sliding window: window_size_chars = SLIDING_WINDOW_SIZE*4, stride = SLIDING_STRIDE_SIZE*4
# Moves by stride_chars, creates overlapping windows
# Output fields: url, title, text, strategy="sliding", chunk_index, window_index, overlap_tokens
```

**Strategy 4 — Parent-Child** (`parent_child_chunk`):
```python
# Returns TUPLE: (child_chunks, parent_chunks)
# Parents: RecursiveCharacterTextSplitter(chunk_size=PARENT_CHUNK_SIZE*4)
# Children: RecursiveCharacterTextSplitter(chunk_size=CHILD_CHUNK_SIZE*4) within each parent
# Children have parent_id linking them back: f"{url}::parent::{parent_idx}"
# Output: children have child_id, parent_id, strategy="child"
#          parents have parent_id, strategy="parent"
```

**Strategy 5 — Late Chunking** (`late_chunk_index` + `late_chunk_split`):
```python
# INDEX TIME: late_chunk_index() creates large base passages (LATE_CHUNK_BASE_SIZE*4 chars)
#   Output: strategy="late_chunk_base", splittable=True
# QUERY TIME: late_chunk_split(passage, query) splits near query term positions
#   Returns up to 5 chunks with context_window around matches
```

**ChunkingService class**:
```python
service = ChunkingService()
chunks = service.chunk(documents, strategy="semantic")    # Returns list of chunk dicts
strategies = service.available_strategies()               # ["semantic", "fixed", "sliding", "parent_child", "late_chunk"]
```

### simple_crawler.py — SimpleWebCrawler

```python
crawler = SimpleWebCrawler(
    base_url="https://www.nawaloka.com",
    max_depth=3,
    exclude_patterns=["/login", "/admin"]
)

documents = crawler.crawl(
    start_urls=["https://www.nawaloka.com", ...],
    request_delay=2.0    # Polite delay between requests
)

# Each document: {url, title, content (markdown), links, depth_level}
# Filtering: only saves content ≥ 100 chars
# Uses requests.Session with User-Agent header
# BFS traversal with deque
```

### web_crawler.py — NawalokaWebCrawler

```python
crawler = NawalokaWebCrawler(
    base_url="https://www.nawaloka.com",
    max_depth=3,
    exclude_patterns=["/login", "/admin"]
)

# Supports JS-rendered SPAs (React/Vue/Angular)
# Uses Playwright headless Chromium
# Scrolls to trigger lazy loading
# Windows-compatible: spawns fresh thread for ProactorEventLoop
# Non-Windows: uses nest_asyncio for Jupyter compatibility
documents = crawler.crawl(start_urls, request_delay=2.0)
```

### rag_service.py — Standard RAG

```python
# Build chain
chain = build_rag_chain(retriever, llm, k=4, template=RAG_TEMPLATE)
answer = chain.invoke("What are the cardiology services?")

# Or use service class
service = RAGService(retriever, llm, k=4)

result = service.generate("What are the cardiology services?")
# Returns: {answer, evidence, evidence_urls, generation_time, num_docs}

# Streaming
for chunk in service.stream("What services?"):
    print(chunk, end="")

# Batch
results = service.batch(["Q1", "Q2", "Q3"])
```

**LCEL Chain Construction**:
```python
rag_chain = (
    RunnableParallel({
        "context": retriever | format_docs,    # Retrieve + format
        "question": RunnablePassthrough()       # Pass query through
    })
    | rag_prompt                                # Fill prompt template
    | llm                                       # Generate
    | StrOutputParser()                         # Extract string
)
```

### cag_cache.py — Semantic Cache

```python
cache = CAGCache(
    cache_dir=Path("data/cag_cache"),
    embedder=embedder,                # OpenAI or HuggingFace embeddings
    similarity_threshold=0.90,        # 0.90-0.95 recommended
    max_cache_size=1000,
    history_ttl_hours=24.0
)

# Load FAQs (embeddings computed immediately)
cache.load_faqs(["What are the visiting hours?", ...])

# Lookup (semantic matching)
result = cache.get("Tell me visiting hours")
# Returns: {answer, evidence_urls, similarity_score, matched_query, source='faq'}
# Or None if no match above threshold

# Store to history
cache.set("custom question", {"answer": "...", "evidence_urls": [...]})

# Internal: stores embeddings as np.ndarray in pkl files
# Lookup: vectorized cosine similarity via NumPy dot product
```

### cag_service.py — Cache-Augmented Generation

```python
cag_service = CAGService(rag_service, cache)

# Load and pre-warm FAQs
cag_service.load_faqs(["What are the visiting hours?", ...])
cag_service.warm_faqs(verbose=True)  # Generates RAG answers for all pending FAQs

# Query (cache-aware)
result = cag_service.generate("Tell me visiting hours", use_cache=True)
# Returns: {answer, evidence_urls, cache_hit, cache_source, generation_time, 
#           similarity_score, matched_query}
# If hit: cache_hit=True, cache_source='faq'|'history', generation_time=~0ms

# Hit rate tracking
print(f"Hit rate: {cag_service.hit_rate:.1%}")
print(f"FAQ hits: {cag_service._faq_hits}, History hits: {cag_service._history_hits}")
```

### crag_service.py — Corrective RAG

```python
crag_service = CRAGService(
    retriever=retriever,
    llm=llm,
    initial_k=4,     # Initial retrieval count
    expanded_k=8     # Corrective retrieval count
)

result = crag_service.generate(
    query="What heart surgeries are available?",
    confidence_threshold=0.6,
    verbose=True
)
# Returns: {answer, confidence_initial, confidence_final, correction_applied,
#           docs_used, generation_time, evidence_urls, evidence}

# Debug confidence without generating
metrics = crag_service.analyze_confidence("complex query")
# Returns: {query, confidence_initial, confidence_expanded, improvement, docs_initial, docs_expanded}
```

---

## 4. Infrastructure Layer

### llm_services.py — Chat LLM Factory

```python
def get_chat_llm(
    model=None,           # e.g., "anthropic/claude-3-5-sonnet"
    provider=None,        # "openrouter"|"openai"|"groq"|etc.
    tier=None,            # "general"|"strong"|"reason"
    temperature=None,     # 0.0 = deterministic
    max_tokens=None,      # Default 2000
    streaming=None,       # Default False
    **kwargs
) -> ChatOpenAI:
    """Returns ChatOpenAI instance configured for the provider."""
```

**OpenRouter configuration** adds these headers:
```python
default_headers={
    "HTTP-Referer": "https://github.com/zuu-crew/context-engineering",
    "X-Title": "Context Engineering RAG"
}
```

### embeddings.py — Embedding Model Factory

```python
def get_default_embeddings(
    model=None,           # e.g., "text-embedding-3-large"
    provider=None,        # "openrouter"|"openai"
    tier="default",       # "default"|"small"
    batch_size=None,      # Default 100
    show_progress=None,   # Default False
    **kwargs
) -> OpenAIEmbeddings:
    """Returns OpenAIEmbeddings instance. Strips provider prefix for bare model name."""
```

---

## 5. Package Exports (`__init__.py`)

The root `__init__.py` re-exports everything needed for notebook usage:

```python
# Config
from .config import DATA_DIR, VECTOR_DIR, MARKDOWN_DIR, CACHE_DIR, ...

# Domain models
from .domain import Document, Chunk, Evidence, RAGQuery, RAGResponse

# Domain utils
from .domain import format_docs, calculate_confidence, extract_citations, truncate_text

# Infrastructure
from .infrastructure import get_chat_llm, get_default_embeddings

# Application
from .application import ChunkingService
```

Typical notebook import:
```python
from context_engineering import (
    DATA_DIR, VECTOR_DIR, CACHE_DIR,
    get_chat_llm, get_default_embeddings
)
from context_engineering.application.chat_service import RAGService, CAGService, CRAGService, CAGCache
from context_engineering.application.ingest_documents_service import (
    semantic_chunk, fixed_chunk, sliding_chunk, SimpleWebCrawler
)
from context_engineering.domain.prompts import RAG_TEMPLATE
```

---

## 6. Data Formats

### JSONL Corpus (`nawaloka_docs.jsonl`)
```json
{"url": "https://www.nawaloka.com/heart-centre", "title": "Heart Centre", "content": "# Heart Centre\n\n...", "links": [...], "depth_level": 1}
```

### JSONL Chunks (`chunks_semantic.jsonl`)
```json
{"url": "...", "title": "...", "text": "chunk content...", "strategy": "semantic", "chunk_index": 0, "heading": "Heart Centre"}
```

### ChromaDB Metadata
```python
# Each document in ChromaDB has:
{
    "url": "https://www.nawaloka.com/heart-centre",
    "title": "Heart Centre",
    "strategy": "semantic",
    "chunk_index": 0,
    "heading": "Heart Centre"  # (semantic only)
}
```

### CAG Cache PKL Structure
```python
# cag_faqs.pkl / cag_history.pkl contain:
{
    "md5_hash_key": {
        "query": "original question text",
        "embedding": np.ndarray,          # shape (3072,) for text-embedding-3-large
        "answer": "generated answer text",
        "evidence_urls": ["url1", "url2"],
        "has_response": True,
        "is_faq": True,                   # (FAQ only)
        "timestamp": 1709750400.0
    }
}
```
