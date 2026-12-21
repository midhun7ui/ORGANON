# Provider Registry Matrix

All swappable components register with `Registry` ([Organon/core/registry.py](../../Organon/core/registry.py)) during `Organon.initialize()`.

| Category | Built-In Registered Provider Names |
| :--- | :--- |
| `document_loader` | `text`, `markdown`, `web`, `pdf`, `docx` |
| `preprocessor` | `security_scanner`, `pii_redaction`, `text_normalizer` |
| `chunker` | `fixed_size`, `recursive`, `structure_aware`, `semantic` |
| `embedding` | `sentence_transformers`, `openai_compatible`, `openai` |
| `metadata_store` | `postgresql` |
| `vector_store` | `chroma`, `qdrant`, `pinecone`, `weaviate`, `faiss` |
| `retriever` | `dense`, `bm25`, `hybrid` |
| `reranker` | `lexical`, `cross_encoder` |
| `llm` | `openai_compatible`, `openai`, `ollama`, `mistral`, `anthropic` |
| `cache` | `in_memory`, `redis` |
| `authentication` | `api_key`, `jwt` |
| `authorization` | `permissions`, `rbac` |
| `resource_authorization` | `in_memory_acl`, `tenant_acl` |
| `logging` | `standard` |
| `tracing` | `standard`, `opentelemetry`, `langfuse`, `arize_phoenix`, `phoenix` |
| `metrics` | `standard` |
