# Embeddings & Vector Stores

## Embedding Providers

| Name | Class | Notes |
| :--- | :--- | :--- |
| `sentence_transformers` | `SentenceTransformerProvider` | Local CPU/GPU model (`sentence-transformers/all-MiniLM-L6-v2` by default) |
| `openai_compatible` / `openai` | `OpenAICompatibleEmbeddingProvider` | Async OpenAI-compatible `/embeddings` HTTP client |

## Vector Store Providers

| Name | Class | Notes |
| :--- | :--- | :--- |
| `chroma` | `ChromaVectorStore` | ChromaDB HTTP client (`host`, `port`, `collection_name`) |
| `qdrant` | `QdrantVectorStore` | Qdrant HTTP/gRPC backend with strict tenant filtering |
| `pinecone` | `PineconeVectorStore` | Pinecone index host adapter with tenant isolation |
| `weaviate` | `WeaviateVectorStore` | Weaviate client backend |
| `faiss` | `FAISSVectorStore` | Local in-process FAISS vector index |

## Shared Metadata Validation

All vector stores share [core/vectorstores/validation.py](../../Organon/core/vectorstores/validation.py), enforcing:
- Non-empty `tenant_id` on every `upsert`, `search`, and `delete` call
- Equal lengths for `ids`, `vectors`, `documents`, and optional `metadatas`
- Rejection of caller-supplied reserved keys (`tenant_id`, `organon_document_id`)
