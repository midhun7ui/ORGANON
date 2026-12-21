# Testing Guide

Pytest configuration is defined in [pytest.ini](../../pytest.ini) (`asyncio_mode = auto`, `testpaths = Organon/tests`, `pythonpath = Organon`). Test environment variables load automatically via [Organon/tests/conftest.py](../../Organon/tests/conftest.py) from `organon.env` (`override=False`).

## Test Suites

### 1. Offline Unit Suite (Zero External Services)

```bash
.env/bin/pytest -m "not integration" --ignore=Organon/tests/test_sentence_transformers.py -q
```

Covers engine ingestion/query, guardrails, chunkers, preprocessors, loaders, hybrid retrieval, rerankers, LLM providers, security hardening, performance optimizations, observability/evaluation, configuration/orchestration, API/CLI, and deployment manifests (`473 passed`).

### 2. Local Embedding Model Suite

Requires cached `sentence-transformers/all-MiniLM-L6-v2` (or network download once):

```bash
HF_HUB_OFFLINE=1 .env/bin/pytest Organon/tests/test_sentence_transformers.py -q
```

Covers `SentenceTransformerProvider` initialization and real vector normalization (`12 passed`).

### 3. Live Integration Suite (`postgres` + `chroma`)

Requires running Docker/local instances and Alembic schema applied:

```bash
docker compose --env-file organon.env up -d --wait postgres chroma
PYTHONPATH=Organon .env/bin/python -m core migrate
.env/bin/pytest -m integration -v
```

Covers live `ChromaVectorStore` tenant isolation and `PostgreSQLDatabase` / `PostgreSQLMetadataStore` versioning (`22 passed`).
