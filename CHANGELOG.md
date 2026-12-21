# Changelog

All notable changes to ORGANON will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-21

### Added
- **Data Ingestion Pipeline:** Async `IngestionPipeline` with TXT, Markdown, PDF, DOCX, and Web loaders; `security_scanner`, `pii_redaction`, and `text_normalizer` preprocessors; `fixed_size`, `recursive`, `structure_aware`, and `semantic` chunkers; bounded parallel batch ingestion (`ingest_documents_batch`).
- **Retrieval & Generation Pipeline:** `dense`, `bm25`, and `hybrid` (Reciprocal Rank Fusion) retrievers; `lexical` and `cross_encoder` rerankers with configurable `rerank_depth`; `ContextBuilder` with deterministic `sufficient_context=False` guardrails; `OutputValidator`; streaming and non-streaming LLM providers (`openai_compatible`, `openai`, `ollama`, `mistral`, `anthropic`).
- **Vector Stores & Embeddings:** Built-in `chroma`, `qdrant`, `pinecone`, `weaviate`, and `faiss` vector stores; `sentence_transformers` and `openai_compatible`/`openai` embedding providers; PostgreSQL SQLAlchemy/asyncpg metadata store with Alembic migrations.
- **Security Layer:** Fail-closed `SecurityManager`, `api_key` and `jwt` authentication providers, `permissions` and `rbac` authorization providers, `in_memory_acl` and YAML-friendly `tenant_acl` (`TenantScopedResourceACLProvider`) resource authorization, `SecurityAuditLogger`, `SecurityConfig.require_tls` endpoint validation, context breakout escaping, and query/stream PII redaction.
- **Performance Optimization:** Tenant-isolated `SemanticCache`, `in_memory` and `redis` cache providers, chunk coalescing (`min_chunk_size`), concurrent active-version filtering, and `StreamingTextSanitizer`.
- **Observability & Evaluation:** Structured logging, `StandardMetricsProvider`, tracing adapters (`standard`, `opentelemetry`, `langfuse`, `arize_phoenix`/`phoenix`), `CostEstimator`, `SecurityAnomalyDetector`, `EvaluationSuite`, and `InMemoryFeedbackStore`.
- **Configuration & Developer Interfaces:** Dynamic `${VAR:-default}` resolution across YAML values and keys, per-tenant `TenantConfig`, `PipelineOrchestrator`, FastAPI REST & SSE server with ASGI 3.0 fallback (`OrganonASGIApp`), and `organon` Typer CLI (`ingest`, `query`, `serve`, `migrate`, `health`).
- **Deployment & Tooling:** `pyproject.toml`, non-root `Dockerfile`, `scripts/docker-entrypoint.sh`, `docker-compose.yml` (`postgres`, `chroma`, optional `redis`, `organon-api`), `.env.example`, and `config.local.yaml`.
