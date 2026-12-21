# ORGANON — Data Flow Design

**The Modular RAG Framework**

**Status:** Implemented (`0.1.0`)  
**Document Type:** Pipeline Execution Specification

---

## 1. Overview

ORGANON executes two core workflows coordinated by `OrganonEngine`:

1. **Document Ingestion Pipeline** — Converts raw files or URLs into sanitized, chunked, embedded, tenant-scoped records across PostgreSQL metadata and the configured vector store.
2. **Query & Generation Pipeline** — Authenticates, authorizes, retrieves, filters, reranks, constructs safe context, and generates or streams cited responses.

---

## 2. Document Ingestion Pipeline

### Flow

`Credentials + Source → SecurityManager (AuthN + document:write ACL) → DocumentLoader → Preprocessors → Chunker → Metadata Version (PENDING) → EmbeddingProvider → VectorStore Upsert → Metadata Version (ACTIVE) → Tenant SemanticCache Invalidation`

### Stage Details

1. **Authorization & Isolation:** `SecurityManager.authorize_resources(action="document:write", ...)` authenticates the caller (`api_key` or `jwt`), resolves `tenant_id`, verifies `"document:write"` action permission, and evaluates the resource ACL (`in_memory_acl` / `tenant_acl`). Reserved metadata keys (`tenant_id`, `organon_document_id`) supplied by callers are rejected (`SecurityError`).
2. **Loading (`core/documents/`):** Selects explicit loader or infers loader by file extension/URL (`text`, `markdown`, `pdf`, `docx`, `web`).
3. **Preprocessing (`core/ingestion/preprocessors/`):** Runs configured processors (`security_scanner`, `pii_redaction`, `text_normalizer`) tracking `redacted_count` and `security_flagged`.
4. **Chunking (`core/chunking/`):** Splits document via `fixed_size`, `recursive`, `structure_aware`, or `semantic` chunkers while propagating document and section metadata.
5. **Versioning (`core/metadata/`):** Computes SHA-256 content hashes and persists `DocumentRecord` / `DocumentVersionRecord` state (`PENDING` → `ACTIVE`, or `FAILED` if indexing fails), ensuring rollback safety without leaking partial versions.
6. **Batch Execution:** `ingest_documents_batch()` uses an `asyncio.Semaphore(max_concurrency)` to process multiple `IngestionItem` records concurrently while preserving per-document failure isolation.
7. **Cache Invalidation:** On successful tenant ingestion, `SemanticCache.invalidate_tenant(tenant_id)` clears stale tenant semantic entries.

---

## 3. Query & Generation Pipeline

### Flow

`Credentials + Query → SecurityManager (AuthN + document:read) → QueryGuardrail → SemanticCache Check → Retrieval (Dense / BM25 / Hybrid RRF) → Concurrent Active-Version Filter → Resource ACL Filter → Reranking → ContextBuilder → [Sufficient? No: Safe Response | Yes: LLM Generate / Stream] → OutputValidator → Telemetry / Audit / Evaluation → QueryResult`

### Stage Details

1. **Query Validation & Redaction:** `QueryGuardrail` rejects invalid or prompt-injection queries (strict mode) and redacts PII/secrets when `security.redact_query_pii` or `security.redact_query_secrets` is enabled.
2. **Semantic Cache Check:** If `retrieval.semantic_cache_enabled` is enabled, `SemanticCache` embeds the query and searches strictly within `tenant_id`. Cache hits verify current resource ACL authorization for all cited `document_id`s before returning cached answers.
3. **Retrieval (`core/retrieval/`):**
   - `dense`: Queries configured `VectorStore` with enforced `tenant_id` equality filter (`top_k * oversample_factor` candidates).
   - `bm25`: In-memory sparse keyword scoring.
   - `hybrid`: Combines dense vector search and sparse BM25 via Reciprocal Rank Fusion (`fusion.py`).
4. **Active-Version & Resource ACL Filtering:** Candidate chunks are concurrently verified against active metadata versions (`enforce_version_check`) and filtered through `SecurityManager.filter_authorized_resources(action="document:read")`. Provider failures fail closed.
5. **Reranking:** Optionally deduplicates candidates (`deduplicate_before_rerank`), slices to `rerank_depth`, and applies `lexical` or `cross_encoder` reranking down to `reranker_top_n` / `top_k`.
6. **Context Construction (`ContextBuilder`):** Orders chunks within `max_context_chars`, escapes context delimiter tags to mitigate prompt injection, constructs indexed citations, and compares `top_score` against `min_relevance_score`.
7. **Conditional LLM Invocation:**
   - If `sufficient_context` is `False`, the LLM is **not called**; `OrganonEngine` returns `retrieval.insufficient_context_message` with `citations=[]` and `insufficiency_reason`.
   - If `sufficient_context` is `True`, `LLMProvider.generate()` or `stream()` executes with tenant/pipeline defaults for prompt, temperature, and `max_tokens`.
8. **Output Validation & Streaming Sanitization:** `OutputValidator` checks non-streaming responses for policy/PII leaks; `StreamingTextSanitizer` scrubs PII incrementally across SSE chunks.
9. **Observability, Cost & Evaluation:** `StandardMetricsProvider`, configured tracer (`standard`, `opentelemetry`, `langfuse`, `arize_phoenix`), `CostEstimator`, `SecurityAnomalyDetector`, and optional `EvaluationSuite` record execution telemetry without exposing unauthorized content.

---

**ORGANON — Build your RAG. Your architecture. Your choice.**
