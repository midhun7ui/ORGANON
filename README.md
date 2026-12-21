# ORGANON

**The Modular RAG Framework**

An open-source, security-first, provider-agnostic framework for building, configuring, evaluating, and deploying Retrieval-Augmented Generation (RAG) systems.

---

## Architecture

![ORGANON System Architecture](docs/assets/Visual%20Architecture.jpeg)

---

## Capabilities

- **A. Data Ingestion Pipeline** — TXT, Markdown, PDF, DOCX, and Web loaders; security scanning, PII/secret redaction, and text normalization preprocessors; `fixed_size`, `recursive`, `structure_aware`, and `semantic` chunkers; SHA-256 content versioning and bounded parallel batch ingestion.
- **B. Retrieval & Generation Pipeline** — Dense vector search, sparse BM25 keyword search, hybrid RRF fusion, configurable reranking (`lexical`, `cross_encoder`), citation-preserving `ContextBuilder`, deterministic `sufficient_context=False` short-circuiting, output validation, and SSE token streaming.
- **C. Provider Abstraction Layer** — Swap components in YAML via `Registry` without core code changes:
  - Embeddings: `sentence_transformers`, `openai_compatible` (`openai`)
  - Vector Stores: `chroma`, `qdrant`, `pinecone`, `weaviate`, `faiss`
  - LLMs: `openai_compatible` (`openai`), `ollama`, `mistral`, `anthropic`
  - Caches: `in_memory`, `redis`
  - Metadata Store: `postgresql` (SQLAlchemy async + Alembic)
- **D. Cross-Cutting Security** — Fail-closed `SecurityManager` with `api_key` and `jwt` authentication, `permissions` and `rbac` authorization, `in_memory_acl` and `tenant_acl` resource ACL enforcement, strict tenant isolation, `require_tls` validation, PII/secret scrubbing, prompt-injection context escaping, and `SecurityAuditLogger`.
- **E. Performance Optimization** — Tenant-scoped `SemanticCache`, bounded concurrent ingestion, `min_chunk_size` coalescing, concurrent active-version verification, configurable `rerank_depth`, and `StreamingTextSanitizer`.
- **F. Observability & Evaluation** — Execution tracing (`standard`, `opentelemetry`, `langfuse`, `arize_phoenix`), `StandardMetricsProvider`, cost estimation, security anomaly detection, `EvaluationSuite`, and user feedback capture.
- **G. Configuration & Orchestration** — YAML schema validation, `${VAR:-default}` environment variable resolution, per-tenant runtime overrides (`TenantConfig`), and `PipelineOrchestrator`.
- **H. Developer Interfaces & Deployment** — Python SDK, FastAPI REST/SSE API (with `OrganonASGIApp` fallback), Typer CLI (`organon`), non-root `Dockerfile`, and `docker-compose.yml`.

---

## Quick Start (Docker Compose)

1. **Create your environment file:**
   ```bash
   cp .env.example organon.env
   ```
   Review database ports, API key, and LLM variables in `organon.env` (`ORGANON_LLM_BASE_URL`, `ORGANON_LLM_MODEL`, `ORGANON_LLM_API_KEY`).

2. **Start PostgreSQL, ChromaDB, and the ORGANON API:**
   ```bash
   docker compose --env-file organon.env up -d --build
   ```

3. **Verify health & run your first request:**
   ```bash
   curl -s http://127.0.0.1:8080/health

   curl -s -X POST http://127.0.0.1:8080/v1/ingest \
     -H "Content-Type: application/json" \
     -H "X-API-Key: organon-local-dev-key" \
     -d '{"source": "/app/requirements.txt", "document_id": "demo-reqs"}'

   curl -s -X POST http://127.0.0.1:8080/v1/query \
     -H "Content-Type: application/json" \
     -H "X-API-Key: organon-local-dev-key" \
     -d '{"query": "Which packages are required by ORGANON?", "top_k": 5}'
   ```

See [docs/getting-started/quickstart.md](docs/getting-started/quickstart.md) and [docs/deployment/docker.md](docs/deployment/docker.md) for local CLI, Python SDK, and Redis profile usage.

---

## Documentation

- **Getting Started:** [Installation](docs/getting-started/installation.md) · [Quickstart](docs/getting-started/quickstart.md) · [Configuration](docs/getting-started/configuration.md)
- **Architecture:** [Overview](docs/Architecture/overview.md) · [System Design](docs/Architecture/system-design.md) · [Data Flow](docs/Architecture/data-flow.md) · [Folder Structure](docs/Architecture/Folder%20Structure.md) · [ADR-0001](docs/decision/0001-project-architecture.md)
- **Concepts & Providers:** [Ingestion](docs/concepts/ingestion.md) · [Embeddings & Vector Stores](docs/concepts/embeddings-and-vector-stores.md) · [Retrieval & Generation](docs/concepts/retrieval-and-generation.md) · [Providers](docs/concepts/providers.md) · [Observability & Evaluation](docs/concepts/observability-and-evaluation.md)
- **Security:** [Security Overview](docs/security/overview.md) · [Multi-Tenancy & ACLs](docs/security/multi-tenancy.md)
- **API & CLI:** [API & CLI Reference](docs/api-reference/overview.md)
- **Deployment:** [Docker Deployment](docs/deployment/docker.md) · [Production Checklist](docs/deployment/production.md)
- **Development:** [Testing Guide](docs/development/testing.md) · [Provider Development](docs/development/provider-development.md) · [Contributing](CONTRIBUTING.md)

---

## Community & Governance

- [Security Policy](SECURITY.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)
- [License (MIT)](LICENSE)

---

<p align="center">

**ORGANON** — Build your RAG. Your architecture. Your choice.

</p>
