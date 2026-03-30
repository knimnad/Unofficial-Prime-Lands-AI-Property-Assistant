# Agent Instructions — Building a Production Project from This Reference

## Purpose of This Document

You are an AI agent about to build a **production-level RAG application** for a client. This project (`context_engineering`) is the reference architecture. Your new project should follow the same structure, patterns, and conventions described in these documentation files.

This document tells you exactly how to use this reference to build the new project correctly.

---

## How to Read the Reference Documentation

| Document | What You Learn |
|---|---|
| `01_PROJECT_OVERVIEW.md` | What the system does, tech stack, data pipeline, three RAG approaches, key design decisions |
| `02_ARCHITECTURE.md` | 3-layer architecture, layer responsibilities, design patterns, dependency graph, config hierarchy |
| `03_FOLDER_STRUCTURE.md` | Every file and folder with purpose, import chain, file-by-file reference |
| `04_CODEBASE_GUIDE.md` | Actual code patterns, method signatures, data formats, LCEL chains, cache internals |
| `05_AGENT_INSTRUCTIONS.md` | This file — how to apply all of the above to build a new project |

---

## Step-by-Step: Building the New Project

### Phase 1: Scaffold the Structure

Create the exact folder structure from `03_FOLDER_STRUCTURE.md`. The hierarchy MUST be:

```
new_project/
├── config/
│   ├── config.yaml
│   ├── models.yaml
│   └── faqs.yaml             (or domain-specific equivalent)
├── data/
│   ├── <domain>_markdown/
│   ├── <domain>_docs.jsonl
│   ├── vectorstore/
│   └── cag_cache/
├── src/
│   └── <package_name>/
│       ├── __init__.py
│       ├── config.py
│       ├── domain/
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── utils.py
│       │   ├── prompts/
│       │   │   ├── __init__.py
│       │   │   └── rag_templates.py
│       │   └── tools/
│       │       └── __init__.py
│       ├── application/
│       │   ├── __init__.py
│       │   ├── ingest_documents_service/
│       │   │   ├── __init__.py
│       │   │   ├── chunkers.py
│       │   │   ├── simple_crawler.py
│       │   │   └── web_crawler.py
│       │   ├── chat_service/
│       │   │   ├── __init__.py
│       │   │   ├── rag_service.py
│       │   │   ├── cag_cache.py
│       │   │   ├── cag_service.py
│       │   │   └── crag_service.py
│       │   └── evaluation_service/
│       │       └── __init__.py
│       └── infrastructure/
│           ├── __init__.py
│           ├── llm_providers/
│           │   ├── __init__.py
│           │   ├── llm_services.py
│           │   └── embeddings.py
│           ├── db/
│           │   └── __init__.py
│           ├── api/
│           │   └── __init__.py
│           └── monitoring/
│               └── __init__.py
├── notebooks/
│   ├── 01_crawl.ipynb
│   ├── 02_chunk_and_embed.ipynb
│   └── 03_chat_demo.ipynb
├── docs/
├── pyproject.toml
├── requirements.txt
├── .env.example
└── README.md
```

### Phase 2: Implement Configuration

1. **Copy the config.py pattern exactly**: YAML loading → nested dict extraction → module-level constants → helper functions
2. **Create config.yaml** with the client's domain settings (change provider, chunking params, etc.)
3. **Create models.yaml** with all supported LLM providers and tiers
4. **Create faqs.yaml** with the client's domain-specific FAQs
5. **Never** put secrets in config files — only in `.env`

### Phase 3: Implement Domain Layer

1. **models.py**: Create dataclasses for the domain. Keep the same structure (`Document`, `Chunk`, `Evidence`, `RAGQuery`, `RAGResponse`) but adjust field names/validations for the client's domain.
2. **utils.py**: Keep `format_docs()`, `calculate_confidence()`, `extract_citations()`, `truncate_text()`. These are domain-agnostic.
3. **prompts/rag_templates.py**: **Rewrite prompts** for the client's domain. The reference prompts are hospital-specific. You MUST change:
   - System role description
   - Grounding rules
   - Response format (Key Facts, Answer, Contact info)
   - Safety disclaimers

### Phase 4: Implement Infrastructure Layer

1. **llm_services.py**: Copy the factory pattern. The `get_chat_llm()` function is provider-agnostic — just update the config.
2. **embeddings.py**: Copy as-is. The `get_default_embeddings()` function works for any domain.
3. Keep `db/`, `api/`, `monitoring/` as placeholders unless the client needs them.

### Phase 5: Implement Application Layer

1. **chunkers.py**: Copy all 5 strategies. They are domain-agnostic. Adjust config values if needed.
2. **Crawlers**: If the client has a different website:
   - `simple_crawler.py`: Change `base_url`, `exclude_patterns`, content extraction logic
   - `web_crawler.py`: Change selectors for JS-rendered content
3. **rag_service.py**: Copy the LCEL chain pattern. Change nothing unless the prompt template changes.
4. **cag_cache.py**: Copy as-is. It's completely domain-agnostic.
5. **cag_service.py**: Copy as-is. Just wire it to the new RAGService.
6. **crag_service.py**: Copy as-is. Adjust `confidence_threshold` in config if needed.

### Phase 6: Create Notebooks

1. **01_crawl.ipynb**: Adapt seed URLs and crawl settings for the client's website
2. **02_chunk_and_embed.ipynb**: Same pipeline, may need to adjust embedding model
3. **03_chat_demo.ipynb**: Same structure — initialize services, run queries, compare RAG/CAG/CRAG

---

## Critical Rules (DO NOT VIOLATE)

### Architecture Rules

1. **Dependencies flow inward only**: Infrastructure → Application → Domain. Domain has ZERO external dependencies.
2. **config.py is the SINGLE source of truth** for non-secret configuration. Never read config from environment variables elsewhere.
3. **Secrets in `.env` ONLY**. Never hardcode API keys.
4. **Every `__init__.py` must export** the public symbols from its submodules.
5. **Use modern LangChain LCEL** (`RunnableParallel`, `|` operator). Never use legacy chains (`RetrievalQA`, `create_stuff_documents_chain`).

### Code Style Rules

1. All modules have docstrings at the top explaining purpose and provides
2. All classes have docstrings with Usage examples
3. All public functions have Args/Returns docstrings
4. Use `dataclasses` for domain models (not Pydantic)
5. Use factory functions for infrastructure (not classes)
6. Use service classes for application logic
7. Type hints on all function signatures

### LCEL Chain Pattern

Always construct RAG chains this way:
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

rag_chain = (
    RunnableParallel({
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    })
    | ChatPromptTemplate.from_template(template)
    | llm
    | StrOutputParser()
)
```

### CAG Cache Pattern

Always implement semantic caching this way:
```python
# 1. Embed query once
query_embedding = embedder.embed_query(query)

# 2. Vectorized cosine similarity against all cached embeddings
query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
cache_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
similarities = np.dot(cache_norms, query_norm)

# 3. Check if best match exceeds threshold
best_idx = np.argmax(similarities)
if similarities[best_idx] >= threshold:  # 0.90 recommended
    return cached_response
```

### CRAG Confidence Pattern

Always implement confidence scoring with these three factors:
```python
confidence = (
    0.5 * keyword_overlap +    # query_words ∩ doc_words
    0.3 * content_richness +   # avg_doc_length / 500
    0.2 * strategy_diversity   # unique_strategies / 3
)
```

---

## What to Customize for Each Client

| Component | What to Change | What to Keep |
|---|---|---|
| **Prompts** | Role description, grounding rules, response format, safety disclaimers, contact info | Template structure (`{context}`, `{question}` variables) |
| **FAQs** | All questions (domain-specific) | YAML structure (categories → lists) |
| **Crawlers** | base_url, exclude_patterns, seed URLs, content selectors | BFS algorithm, rate limiting, markdown conversion |
| **Config values** | Provider, model names, chunk sizes, similarity thresholds | Config loading pattern, YAML structure |
| **Data paths** | Directory names | Path resolution logic |
| **Models** | Field names/validations if domain requires | Dataclass pattern, Evidence/RAGResponse structure |
| **Everything else** | Nothing | Keep the architecture, patterns, and code structure identical |

---

## Common Pitfalls to Avoid

1. **Don't use legacy LangChain chains**. No `RetrievalQA`, no `create_stuff_documents_chain`. Use LCEL only.
2. **Don't scatter config across files**. All config constants must come from `config.py`.
3. **Don't put business logic in infrastructure**. LLM factories just create instances — they don't process data.
4. **Don't skip `__init__.py` exports**. Every package's `__init__.py` must cleanly export its public API.
5. **Don't use Pydantic for domain models**. Use `dataclasses` to keep the domain layer dependency-free.
6. **Don't hardcode model names**. Always use config values or factory function parameters.
7. **Don't skip the CAG two-tier design**. Static FAQs + Dynamic History is intentional — FAQs never expire, history has TTL.
8. **Don't forget token counting**. All chunkers use `tiktoken` for accurate token counting, not `len()`.
9. **Don't modify the `config.py` loading pattern**. It uses `_load_yaml()` + `_get_nested()` with defaults — this is battle-tested.
10. **Don't skip verbose logging in services**. All `generate()` methods accept `verbose=True` for debugging.

---

## Quality Checklist Before Delivery

- [ ] All 3 layers exist: domain, application, infrastructure
- [ ] `config.py` loads from YAML and exports constants
- [ ] `.env` has all required API keys, `.env.example` is committed
- [ ] All 5 chunking strategies work
- [ ] RAG service generates answers with citations
- [ ] CAG service returns cache hits for paraphrased FAQs
- [ ] CRAG service applies corrective retrieval on low confidence
- [ ] Prompts are customized for the client's domain
- [ ] FAQs are populated and pre-warmed
- [ ] All notebooks run end-to-end
- [ ] No hardcoded API keys anywhere in code

---

## Summary

This reference project (`context_engineering`) demonstrates a production-ready RAG system with:

- **3-layer architecture** (Domain → Application → Infrastructure)
- **YAML-driven configuration** with a single Python config module
- **5 chunking strategies** for document ingestion
- **3 retrieval-generation approaches** (RAG, CAG, CRAG)
- **Multi-provider LLM support** via OpenRouter or direct APIs
- **Semantic caching** with NumPy-powered cosine similarity
- **Self-correcting retrieval** with confidence scoring

Replicate this structure exactly for the new project. Change only what's domain-specific (prompts, FAQs, URLs, config values). Keep all architectural patterns, code conventions, and service interfaces identical.
