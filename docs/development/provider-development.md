# Provider Development Guide

ORGANON's provider abstraction allows new implementations without altering `OrganonEngine`, `Organon`, or configuration parsing logic.

## Steps to Add a New Provider

1. **Choose the Abstract Interface (`base.py`):**
   - Loaders: `DocumentLoader` in `Organon/core/documents/base.py`
   - Preprocessors: `Preprocessor` in `Organon/core/ingestion/preprocessors/base.py`
   - Chunkers: `Chunker` in `Organon/core/chunking/base.py`
   - Embeddings: `EmbeddingProvider` in `Organon/core/embeddings/base.py`
   - Vector Stores: `VectorStore` in `Organon/core/vectorstores/base.py`
   - Retrievers: `Retriever` in `Organon/core/retrieval/base.py`
   - Rerankers: `Reranker` in `Organon/core/retrieval/rerankers/base.py`
   - LLMs: `LLMProvider` in `Organon/core/generation/base.py`
   - Caches: `CacheProvider` in `Organon/core/cache/base.py`
   - Security: `AuthenticationProvider` / `AuthorizationProvider` / `ResourceAuthorizationProvider` in `Organon/core/security/`
2. **Validate Constructor Inputs & Dependencies Safely:**
   - Raise `ConfigurationError` on invalid configuration values.
   - Lazy-import optional third-party SDKs (inside `connect()` or module factory helpers) so core tests and minimal deployments do not fail when optional drivers are absent.
   - Honor `connect()` / `close()` lifecycle hooks for async clients and pools.
3. **Preserve Security & Tenant Boundaries:**
   - For vector stores, reuse `validate_upsert_inputs()` and `validate_search_inputs()` from `core/vectorstores/validation.py` and always scope searches/deletes by `tenant_id`.
   - For caches, enforce `tenant_id` namespacing on every key.
4. **Register the Provider:**
   - Register your class in the category's `registration.py` module, or register dynamically via `app.registry.register(category=..., name=..., provider=...)`.
5. **Add Unit & Integration Tests:**
   - Test configuration validation, lifecycle cleanup, error mapping (`ProviderError`), tenant isolation, and YAML instantiation.
