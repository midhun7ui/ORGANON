# ORGANON — Repository Structure

```text
ORGANON/
├── Dockerfile                      # Non-root production container image (Python 3.12 + CPU Torch)
├── .dockerignore                   # Excludes local virtualenvs, git state, tests, and env secrets
├── docker-compose.yml              # Full local stack: postgres:17, chroma:1.4.1, optional redis, organon-api
├── alembic.ini                     # Alembic configuration pointing to Organon/migrations
├── pyproject.toml                  # Package metadata, dependencies, extras, and `organon` CLI entrypoint
├── requirements.txt                # Core runtime and test dependencies
├── pytest.ini                      # Pytest asyncio and integration marker configuration
├── .env.example                    # Safe environment variable template
├── config.example.yaml             # Minimal starter YAML configuration
├── config.local.yaml               # Full local & Docker Compose YAML configuration
├── LICENSE                         # MIT License
├── SECURITY.md                     # Security architecture summary and vulnerability disclosure policy
├── CONTRIBUTING.md                 # Development setup, testing rules, and PR checklist
├── CHANGELOG.md                    # Release notes and version history
├── README.md                       # Project overview and quick start
│
├── scripts/
│   └── docker-entrypoint.sh        # Runs optional startup migrations then serves API
│
├── docs/
│   ├── assets/
│   │   └── Visual Architecture.jpeg
│   ├── Architecture/
│   │   ├── overview.md
│   │   ├── system-design.md
│   │   ├── data-flow.md
│   │   └── Folder Structure.md
│   ├── decision/
│   │   └── 0001-project-architecture.md
│   ├── getting-started/
│   │   ├── installation.md
│   │   ├── quickstart.md
│   │   └── configuration.md
│   ├── concepts/
│   │   ├── ingestion.md
│   │   ├── embeddings-and-vector-stores.md
│   │   ├── retrieval-and-generation.md
│   │   ├── providers.md
│   │   └── observability-and-evaluation.md
│   ├── security/
│   │   ├── overview.md
│   │   └── multi-tenancy.md
│   ├── deployment/
│   │   ├── docker.md
│   │   └── production.md
│   ├── development/
│   │   ├── testing.md
│   │   └── provider-development.md
│   └── api-reference/
│       └── overview.md
│
└── Organon/
    ├── docker-compose.yml          # Infra-only Compose (postgres + chroma) for host development
    ├── migrations/                 # Alembic migration environment and versions
    ├── core/
    │   ├── __main__.py             # Enables `python -m core`
    │   ├── application.py          # `Organon` application lifecycle manager
    │   ├── registry.py             # Provider registry
    │   ├── exceptions.py           # Typed error hierarchy
    │   ├── validation.py           # Input validation helpers
    │   ├── api/                    # FastAPI app, ASGI fallback, schemas, service
    │   ├── cache/                  # Cache interfaces, in_memory, redis, SemanticCache
    │   ├── chunking/               # fixed_size, recursive, structure_aware, semantic
    │   ├── cli/                    # Typer CLI commands (ingest, query, serve, migrate, health)
    │   ├── config/                 # Schema dataclasses and `${VAR}` YAML loader
    │   ├── documents/              # Loaders (text, markdown, pdf, docx, web) and models
    │   ├── embeddings/             # sentence_transformers, openai_compatible
    │   ├── engine/                 # OrganonEngine, PipelineOrchestrator, SecurityContext
    │   ├── evaluation/             # EvaluationSuite and InMemoryFeedbackStore
    │   ├── generation/             # LLM providers, OutputValidator, models
    │   ├── ingestion/              # IngestionPipeline, models, preprocessors
    │   ├── metadata/               # PostgreSQL async store and ORM models
    │   ├── observability/          # Logger, metrics, tracers (OTel/Langfuse/Phoenix), telemetry
    │   ├── retrieval/              # Dense, BM25, hybrid, fusion, guardrails, rerankers, context
    │   ├── security/               # SecurityManager, API key/JWT auth, RBAC/permissions, ACLs, audit
    │   └── vectorstores/           # Chroma, Qdrant, Pinecone, Weaviate, FAISS + validation
    └── tests/                      # Unit tests and marked live `integration` tests
```
