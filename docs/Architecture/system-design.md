# ORGANON — System Design

**The Modular RAG Framework**

**Status:** Implemented (`0.1.0`)  
**Document Type:** Technical Architecture Specification

---

## 1. Overview

ORGANON uses a layered, registry-driven architecture. `Organon` manages configuration validation and provider lifecycle, while `OrganonEngine` and `PipelineOrchestrator` execute ingestion, retrieval, generation, streaming, evaluation, and feedback pipelines strictly through abstract interfaces.

---

## 2. Implemented System Modules (`Organon/core/`)

### 2.1 Application, Engine & Registry
- `core/application.py` (`Organon`) — Validates `OrganonConfig`, registers built-in providers, initializes/closes resources, and exposes `health_check()`.
- `core/engine/engine.py` (`OrganonEngine`) — Coordinates fail-closed security, ingestion, hybrid retrieval, context construction, generation, streaming, caching, telemetry, and evaluation.
- `core/engine/orchestrator.py` (`PipelineOrchestrator`) — High-level `from_yaml()` facade exposing `ingest()`, `ingest_batch()`, `retrieve()`, `ask()`, `stream_ask()`, `ingest_and_ask()`, `record_feedback()`, and `health_check()`.
- `core/registry.py` (`Registry`) — Category-scoped runtime factory lookup (`document_loader`, `preprocessor`, `chunker`, `embedding`, `metadata_store`, `vector_store`, `retriever`, `reranker`, `llm`, `cache`, `authentication`, `authorization`, `resource_authorization`, `logging`, `tracing`, `metrics`).
- `core/exceptions.py` — Typed domain exception hierarchy (`ConfigurationError`, `ValidationError`, `AuthenticationError`, `AuthorizationError`, `SecurityError`, `IngestionError`, `RetrievalError`, `GenerationError`, `ProviderError`, `DocumentNotFoundError`, `RegistryError`).

### 2.2 Documents & Ingestion (`core/documents/`, `core/ingestion/`)
- Loaders: `text`, `markdown`, `pdf`, `docx`, `web`.
- Preprocessors: `security_scanner`, `pii_redaction`, `text_normalizer`.
- Orchestration (`core/ingestion/pipeline.py`, `models.py`): Loads content, runs preprocessing, chunks text, embeds vectors, creates version records in `MetadataStore`, activates ready versions, and handles partial failures across bounded concurrent batches.

### 2.3 Chunking (`core/chunking/`)
- `fixed_size` — Token/character window chunking with configurable overlap.
- `recursive` — Separator hierarchy with `min_chunk_size` small-chunk coalescing.
- `structure_aware` — Heading-aware section splitting respecting code fences.
- `semantic` — Embedding similarity boundary splitting with synchronous `chunk()` and native async `achunk()`.

### 2.4 Embeddings & Vector Stores (`core/embeddings/`, `core/vectorstores/`)
- Embeddings: `sentence_transformers` (local CPU/GPU HuggingFace models) and `openai_compatible` / `openai`.
- Vector Stores: `chroma`, `qdrant`, `pinecone`, `weaviate`, and `faiss`. Shared reservation validation (`core/vectorstores/validation.py`) blocks user-supplied `tenant_id` or `organon_document_id` collisions.

### 2.5 Metadata Store & Migrations (`core/metadata/`, `Organon/migrations/`)
- `postgresql` provider backed by SQLAlchemy async engine (`asyncpg`) with `documents` and `document_versions` tables, optimistic lifecycle transitions, and Alembic migrations (`alembic.ini`).

### 2.6 Retrieval & Generation (`core/retrieval/`, `core/generation/`)
- Retrievers: `dense`, `bm25`, and `hybrid` (RRF `fusion.py` merging dense + sparse rankings).
- Guardrails & Validation: `QueryGuardrail` (prompt injection detection, PII/secret redaction) and `OutputValidator` (`StreamingTextSanitizer` for streaming chunks).
- Rerankers: `lexical` (`LexicalOverlapReranker`) and `cross_encoder` (`CrossEncoderReranker`) with configurable `rerank_depth` and `reranker_top_n`.
- Context Builder (`core/retrieval/context.py`): Enforces character budgets, escapes untrusted chunk boundaries, preserves source citations, and computes `sufficient_context` from `min_relevance_score`.
- LLM Providers: `openai_compatible` / `openai`, `ollama`, `mistral`, and `anthropic` (async `httpx` client with streaming SSE parsing and typed `GenerationResponse`/`GenerationChunk` outputs).

### 2.7 Cross-Cutting Security (`core/security/`)
- Authentication: `api_key` (SHA-256 hashed keys, constant-time lookup) and `jwt` (HS256/HS384/HS512 verification).
- Action Authorization: `permissions` and `rbac`.
- Resource ACL Enforcement: `in_memory_acl` (`InMemoryResourceACLProvider`) and YAML-configurable `tenant_acl` (`TenantScopedResourceACLProvider`).
- Audit & Context: `SecurityManager` + `SecurityAuditLogger` + immutable `SecurityContext` (`core/engine/security_context.py`).

### 2.8 Performance, Caching, Observability & Evaluation
- Caching (`core/cache/`): `in_memory` (`InMemoryCacheProvider`), `redis` (`RedisCacheProvider`), and tenant-isolated `SemanticCache` (embedding-similarity lookup + cache invalidation upon tenant ingestion).
- Observability (`core/observability/`): `ObservabilityManager`, `StandardLogger`, `StandardMetricsProvider`, tracing (`standard`, `opentelemetry`, `langfuse`, `arize_phoenix`/`phoenix`), `CostEstimator`, and `SecurityAnomalyDetector`.
- Evaluation (`core/evaluation/`): `EvaluationSuite` metrics (`retrieval_relevance`, `groundedness`, `citation_coverage`) and `InMemoryFeedbackStore`.

### 2.9 Configuration, REST API & CLI (`core/config/`, `core/api/`, `core/cli/`)
- Configuration: Nested YAML parsing, recursive `${VAR:-default}` interpolation in values and string dictionary keys, `TenantConfig` per-tenant tuning, and `SecurityConfig.require_tls` endpoint checks.
- API & CLI: FastAPI app + `OrganonASGIApp` fallback exposing `/health`, `/ready`, `/v1/ingest`, `/v1/ingest/batch`, `/v1/query`, `/v1/query/stream`, `/v1/feedback`, plus Typer commands `ingest`, `query`, `serve`, `migrate`, `health`.

---

## 3. Architectural Constraints Enforced

1. **No Provider Leakage in Core:** Core pipeline classes never branch on vendor internals directly.
2. **Mandatory Fail-Closed Security:** Missing `SecurityManager` or `ResourceAuthorizationProvider` raises `AuthorizationError` rather than falling back to unrestricted access.
3. **Tenant-Keyed Isolation Everywhere:** Every DB query, vector search/delete filter, cache key, semantic cache bucket, and ACL decision requires explicit `tenant_id` equality.
4. **Deterministic No-Context Guardrail:** `sufficient_context=False` short-circuits before LLM invocation and returns no fabricated citations.
5. **Untrusted Content Escaping:** Retrieved context chunks are delimited and escaped against tag-breakout attacks before prompt assembly.

---

**ORGANON — Build your RAG. Your architecture. Your choice.**
