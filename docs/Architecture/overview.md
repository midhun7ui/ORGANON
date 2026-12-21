# ORGANON — Architecture Overview

**The Modular RAG Framework**

> The foundational instrument for contextual AI.

## 1. Introduction

ORGANON is an open-source, modular, security-first, and provider-agnostic framework for building, configuring, evaluating, and deploying Retrieval-Augmented Generation (RAG) systems.

It unifies document ingestion, preprocessing, chunking, embedding models, vector databases, metadata versioning, hybrid retrieval, reranking, LLM generation, caching, observability, and REST/CLI interfaces behind standardized interfaces.

## 2. Core Objectives

- **Modularity:** Every major stage is decoupled behind explicit abstract base classes.
- **Provider Agnostic:** Swap infrastructure providers through YAML configuration and `Registry` without changing core logic.
- **Security First:** Enforce fail-closed authentication, authorization, resource ACLs, tenant isolation, TLS verification, and PII/secret redaction by default.
- **Performance:** Bounded concurrent batch ingestion, tenant-scoped `SemanticCache`, chunk coalescing, concurrent active-version checks, and streaming output sanitization.
- **Observability & Evaluation:** Structured logging, metrics, distributed tracing integrations, token/cost estimation, security anomaly detection, and groundedness/citation evaluation.
- **Production Operations:** Alembic PostgreSQL migrations, Docker Compose orchestration, FastAPI REST/SSE API, and the `organon` Typer CLI.

## 3. High-Level Components (`Organon/core/`)

| Component | Package | Responsibility |
| :--- | :--- | :--- |
| **Application & Engine** | `core.application`, `core.engine` | Lifecycle management (`Organon`), `OrganonEngine`, `PipelineOrchestrator`, `SecurityContext` |
| **Documents & Ingestion** | `core.documents`, `core.ingestion` | Multi-format loaders, preprocessing/sanitization, chunking orchestration, versioning, batch ingestion |
| **Chunking** | `core.chunking` | `fixed_size`, `recursive`, `structure_aware`, and `semantic` chunking strategies |
| **Embeddings** | `core.embeddings` | `sentence_transformers` and `openai_compatible` (`openai`) embedding providers |
| **Metadata Store** | `core.metadata` | `postgresql` async SQLAlchemy/asyncpg store managing documents and active/retired/failed versions |
| **Vector Stores** | `core.vectorstores` | `chroma`, `qdrant`, `pinecone`, `weaviate`, and `faiss` implementations with metadata guards |
| **Retrieval & Reranking** | `core.retrieval` | `dense`, `bm25`, `hybrid` RRF fusion, `QueryGuardrail`, `lexical` and `cross_encoder` rerankers, `ContextBuilder` |
| **Generation & Validation** | `core.generation` | `openai_compatible` (`openai`), `ollama`, `mistral`, and `anthropic` providers; `OutputValidator` |
| **Security** | `core.security` | Fail-closed `SecurityManager`, `api_key`, `jwt`, `permissions`, `rbac`, `in_memory_acl`, `tenant_acl`, `SecurityAuditLogger` |
| **Cache** | `core.cache` | `in_memory`, `redis`, and tenant-scoped `SemanticCache` |
| **Evaluation** | `core.evaluation` | Retrieval relevance, groundedness, citation coverage, `EvaluationSuite`, `InMemoryFeedbackStore` |
| **Observability** | `core.observability` | Structured logging, `StandardMetricsProvider`, `standard`/`opentelemetry`/`langfuse`/`arize_phoenix` tracers, `CostEstimator`, `SecurityAnomalyDetector` |
| **Configuration** | `core.config` | Dataclass schemas, `${VAR:-default}` loader, TLS validation, `TenantConfig` overrides |
| **Developer Interfaces** | `core.api`, `core.cli` | FastAPI + ASGI fallback (`OrganonASGIApp`) HTTP/SSE endpoints and `organon` CLI |

## 4. End-to-End Pipelines

### Ingestion Flow

`Source → Authentication & Write ACL → Loader → Preprocessors → Chunker → Embeddings → Metadata Store & Vector Store → Cache Invalidation`

### Query Flow

`Query → Authentication & Read ACL → QueryGuardrail (Sanitize/Redact) → Semantic Cache Lookup → Dense/BM25/Hybrid Retrieval + Active-Version Filter → Resource ACL Filtering → Reranking → ContextBuilder (Escaping + Sufficiency Check) → LLM Generation → OutputValidator → Audit/Telemetry → Response`

## 5. Architectural Guarantees

1. Providers depend only on core interfaces (`base.py`) and register via `Registry`.
2. Authorization failures and missing security providers fail closed — never bypassed by caches or fallbacks.
3. Cross-tenant isolation (`tenant_id`) is enforced across database rows, vector filters, caches, and ACL decisions.
4. When `ContextBuilder` reports `sufficient_context=False`, `OrganonEngine.query()` returns a deterministic safe response without invoking the LLM.
5. Retrieved chunks are treated as untrusted text and escaped before prompt insertion.

---

**ORGANON — Build your RAG. Your architecture. Your choice.**
