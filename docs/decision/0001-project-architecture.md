# ADR-0001: Modular, Security-First RAG Architecture

- **Status:** Accepted
- **Date:** 2026-12-18 (Updated 2026-12-21)
- **Scope:** Core framework package (`Organon/core/`)

## Context

Production Retrieval-Augmented Generation systems frequently couple document loaders, vector databases, LLM vendors, and authorization logic inside monolithic scripts. Switching embedding models or vector stores forces invasive core edits, while bolted-on authorization creates cross-tenant leakage or prompt-injection risks.

## Decision

1. **Registry-Backed Interface Abstraction:** Every external dependency category (`document_loader`, `preprocessor`, `chunker`, `embedding`, `metadata_store`, `vector_store`, `retriever`, `reranker`, `llm`, `cache`, `authentication`, `authorization`, `resource_authorization`, `logging`, `tracing`, `metrics`) sits behind an abstract base class and is resolved at runtime via `Registry` from YAML configuration (`OrganonConfig`).
2. **Dual Metadata + Vector Architecture:** Lifecycle tracking, SHA-256 content hashes, and active/retired/failed version states live in transactional PostgreSQL (`asyncpg` + Alembic), while embeddings and chunk payloads live in a swappable `VectorStore`. Retrieval filters out non-active versions concurrently.
3. **Fail-Closed Cross-Cutting Security:** `OrganonEngine` refuses all document write, retrieve, query, stream, and feedback operations without a verified `SecurityContext` from `SecurityManager`. Resource-level ACL checks are mandatory and fail closed; `tenant_id` boundaries cannot be overridden by caller metadata or cache entries.
4. **Deterministic Guardrails:** `ContextBuilder` enforces `min_relevance_score`. When context is insufficient (`sufficient_context=False`), the engine never invokes the LLM and never fabricates citations.
5. **Framework-Agnostic API/CLI Layer:** Core business rules stay in `OrganonEngine` and `PipelineOrchestrator`, while `OrganonAPIService` feeds both `FastAPI` and the zero-dependency ASGI 3.0 fallback (`OrganonASGIApp`), plus the `organon` Typer CLI.

## Consequences

- **Positive:** Infrastructure backends can be swapped purely via YAML (`config.local.yaml`, production YAML) without core code changes; security invariants are testable independently with zero external services (`485` offline unit/embedding tests) and verified end-to-end against live containers (`22` integration tests + REST smoke checks).
- **Trade-offs:** Callers and YAML deployments must explicitly configure authentication, authorization, and resource ACL providers (`tenant_acl` or `in_memory_acl`) because insecure open defaults are intentionally disallowed.
