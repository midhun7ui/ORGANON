# Configuration Reference

ORGANON loads YAML configuration through `load_config()` ([Organon/core/config/loader.py](../../Organon/core/config/loader.py)) and validates every section against `OrganonConfig` ([Organon/core/config/schema.py](../../Organon/core/config/schema.py)).

## Environment Variable Interpolation

Both scalar values and string dictionary keys support `${VAR}` and `${VAR:-default}` syntax:

```yaml
metadata_store:
  provider: postgresql
  config:
    database_url: ${ORGANON_DATABASE_URL}

vector_store:
  provider: chroma
  config:
    host: ${ORGANON_CHROMA_HOST:-localhost}
    port: 8000
    collection_name: ${ORGANON_CHROMA_COLLECTION:-organon}
```

> [!NOTE]
> Integer fields such as `vector_store.config.port` must remain integer literals in YAML (`8000`) because providers validate strict `int` types.

## Top-Level Sections

| Section | Required | Purpose |
| :--- | :--- | :--- |
| `metadata_store` | Yes | PostgreSQL connection (`provider: postgresql`, `database_url`) |
| `vector_store` | Yes | Vector backend (`chroma`, `qdrant`, `pinecone`, `weaviate`, `faiss`) |
| `embedding` | Yes | Embedding model (`sentence_transformers`, `openai_compatible`/`openai`) |
| `llm` | Optional | Answer generation (`openai_compatible`/`openai`, `ollama`, `mistral`, `anthropic`) |
| `cache` | Optional | Response/semantic cache backend (`in_memory`, `redis`) |
| `ingestion` | Optional | `default_loader`, `chunker`, `preprocessors`, `max_concurrency` |
| `retrieval` | Optional | `mode` (`dense`/`hybrid`), `default_top_k`, `oversample_factor`, `reranker`, `rerank_depth`, `reranker_top_n`, `min_relevance_score`, `max_context_chars`, `enforce_version_check`, `strict_prompt_injection`, `semantic_cache_*`, `insufficient_context_message` |
| `security` | Optional* | `require_tls`, `redact_query_pii`, `redact_query_secrets`, `audit_logging`, `authentication`, `authorization`, `resource_authorization` (*required unless a `SecurityManager` is injected programmatically) |
| `pipeline` | Optional | `default_system_prompt`, `default_temperature`, `default_max_tokens`, `evaluate_responses` |
| `tenants` | Optional | Mapping of `tenant_id -> TenantConfig` overrides (`default_top_k`, `min_relevance_score`, `rerank_depth`, `reranker_top_n`, `system_prompt`, `temperature`, `max_tokens`, `chunker`, `preprocessors`) |
| `observability` | Optional | `enabled`, `logging`, `tracing`, and `metrics` provider blocks |

## Working Templates

- Minimal starter: [config.example.yaml](../../config.example.yaml)
- Full local & Docker Compose setup: [config.local.yaml](../../config.local.yaml)
