"""
ORGANON - Document Ingestion Pipeline

Coordinates loading, preprocessing, chunking, embedding,
vector storage, and versioned metadata lifecycle management.
"""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.chunking.base import Chunker
from core.documents.base import Document, DocumentLoader
from core.documents.models import DocumentRecord, DocumentVersion
from core.embeddings.base import EmbeddingProvider
from core.exceptions import (
    DocumentAlreadyExistsError,
    IngestionError,
    ProviderError,
    SecurityError,
    ValidationError,
)
from core.ingestion.models import (
    BatchIngestionResult,
    IngestionItem,
    IngestionResult,
)
from core.ingestion.preprocessors.base import Preprocessor, PreprocessorChain
from core.metadata.base import MetadataStore
from core.validation import validate_metadata
from core.vectorstores.base import VectorStore


class IngestionPipeline:
    """Coordinates the document ingestion workflow."""

    _RESERVED_CALLER_METADATA = {
        "tenant_id",
        "organon_document_id",
        "document_id",
        "version_id",
        "chunk_index",
    }

    def __init__(
        self,
        document_loader: DocumentLoader,
        chunker: Chunker,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        preprocessors: Sequence[Preprocessor] | None = None,
        sparse_retriever: Any | None = None,
        embedding_batch_size: int = 64,
        max_embedding_concurrency: int = 2,
        upsert_batch_size: int = 100,
    ) -> None:
        if (
            isinstance(embedding_batch_size, bool)
            or not isinstance(embedding_batch_size, int)
            or embedding_batch_size <= 0
        ):
            raise ValidationError("embedding_batch_size must be a positive integer.")
        if (
            isinstance(max_embedding_concurrency, bool)
            or not isinstance(max_embedding_concurrency, int)
            or max_embedding_concurrency <= 0
        ):
            raise ValidationError("max_embedding_concurrency must be a positive integer.")
        if (
            isinstance(upsert_batch_size, bool)
            or not isinstance(upsert_batch_size, int)
            or upsert_batch_size <= 0
        ):
            raise ValidationError("upsert_batch_size must be a positive integer.")

        self.document_loader = document_loader
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.preprocessors = list(preprocessors) if preprocessors is not None else []
        self._preprocessor_chain = PreprocessorChain(self.preprocessors)
        self.sparse_retriever = sparse_retriever
        self.embedding_batch_size = embedding_batch_size
        self.max_embedding_concurrency = max_embedding_concurrency
        self.upsert_batch_size = upsert_batch_size

    async def _get_or_create_document(
        self,
        document_id: str,
        tenant_id: str,
    ) -> DocumentRecord:
        """Retrieve an existing document or create a new one."""

        document = await self.metadata_store.get_document(
            document_id=document_id,
            tenant_id=tenant_id,
        )

        if document is not None:
            return document

        try:
            return await self.metadata_store.create_document(
                DocumentRecord(
                    id=document_id,
                    tenant_id=tenant_id,
                )
            )

        except DocumentAlreadyExistsError:
            document = await self.metadata_store.get_document(
                document_id=document_id,
                tenant_id=tenant_id,
            )

        if document is None:
            raise

        return document

    async def _create_document_version(
        self,
        document: DocumentRecord,
    ) -> DocumentVersion:
        """Create a new processing version for a document."""

        return await self.metadata_store.create_version(
            document_id=document.id,
            tenant_id=document.tenant_id,
        )

    def _validate_caller_metadata(
        self,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate caller-supplied document metadata and reject reserved keys."""

        if metadata is None:
            return {}

        if not isinstance(metadata, dict):
            raise ValidationError("Document metadata must be a dictionary.")

        validate_metadata([metadata])

        reserved = self._RESERVED_CALLER_METADATA.intersection(metadata.keys())
        if reserved:
            raise SecurityError(
                f"Document metadata contains reserved fields: {sorted(reserved)}"
            )

        return dict(metadata)

    async def _load_documents(
        self,
        source: str | Path,
        document_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Load documents and attach their original document ID."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise IngestionError("Document ID must be a non-empty string.")

        caller_metadata = self._validate_caller_metadata(metadata)
        documents = await self.document_loader.load(source)

        if not documents:
            raise IngestionError("Document loader returned no documents.")

        loaded_documents = []

        for document in documents:
            loaded_document = Document(
                content=document.content,
                metadata={
                    **document.metadata,
                    **caller_metadata,
                    "document_id": document_id,
                },
            )
            loaded_documents.append(loaded_document)

        return loaded_documents

    def _preprocess_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Run security scanning, PII redaction, and normalization preprocessors."""

        if not self.preprocessors:
            return documents

        processed = self._preprocessor_chain.run(documents)
        if not processed:
            raise IngestionError("Preprocessing produced no documents.")

        return processed

    def _chunk_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Split loaded documents into smaller chunks."""

        chunks = []

        for document in documents:
            document_chunks = self.chunker.chunk(document)
            chunks.extend(document_chunks)

        if not chunks:
            raise IngestionError("Chunking produced no chunks.")

        return chunks

    async def _embed_chunks(
        self,
        chunks: list[Document],
    ) -> list[list[float]]:
        """Generate embeddings for document chunks using bounded parallel batches."""

        texts = [chunk.content for chunk in chunks]
        if not texts:
            return []

        if len(texts) <= self.embedding_batch_size:
            embeddings = await self.embedding_provider.embed_documents(texts)
            if len(embeddings) != len(chunks):
                raise ProviderError(
                    "Embedding provider returned an unexpected number of vectors."
                )
            return embeddings

        batches = [
            texts[start : start + self.embedding_batch_size]
            for start in range(0, len(texts), self.embedding_batch_size)
        ]
        semaphore = asyncio.Semaphore(self.max_embedding_concurrency)

        async def _embed_batch(batch_texts: list[str]) -> list[list[float]]:
            async with semaphore:
                batch_vectors = await self.embedding_provider.embed_documents(batch_texts)
                if len(batch_vectors) != len(batch_texts):
                    raise ProviderError(
                        "Embedding provider returned an unexpected number of vectors."
                    )
                return batch_vectors

        batch_results = await asyncio.gather(*(_embed_batch(batch) for batch in batches))
        flattened: list[list[float]] = []
        for batch_vectors in batch_results:
            flattened.extend(batch_vectors)
        return flattened

    async def _store_chunks(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
        tenant_id: str,
        version_id: str,
    ) -> None:
        """Store version-specific document chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise IngestionError("Number of chunks and embeddings must match.")

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise IngestionError("Tenant ID must be a non-empty string.")

        if not isinstance(version_id, str) or not version_id.strip():
            raise IngestionError("Version ID must be a non-empty string.")

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            document_id = chunk.metadata.get("document_id")

            if not isinstance(document_id, str) or not document_id.strip():
                raise IngestionError("Chunk is missing its document ID.")

            chunk_id = f"{version_id}:{index}"

            ids.append(chunk_id)
            documents.append(chunk.content)

            metadata = chunk.metadata.copy()
            metadata.update(
                {
                    "document_id": document_id,
                    "version_id": version_id,
                    "chunk_index": index,
                }
            )
            metadatas.append(metadata)

        for start in range(0, len(ids), self.upsert_batch_size):
            end = start + self.upsert_batch_size
            batch_ids = ids[start:end]
            batch_vectors = embeddings[start:end]
            batch_docs = documents[start:end]
            batch_metas = metadatas[start:end]

            await self.vector_store.upsert(
                ids=batch_ids,
                vectors=batch_vectors,
                documents=batch_docs,
                metadatas=batch_metas,
                tenant_id=tenant_id,
            )

            if self.sparse_retriever is not None:
                await self.sparse_retriever.upsert(
                    ids=batch_ids,
                    documents=batch_docs,
                    metadatas=batch_metas,
                    tenant_id=tenant_id,
                )

    async def ingest_document(
        self,
        source: str | Path,
        document_id: str,
        tenant_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest a document and return a structured IngestionResult."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise IngestionError("Tenant ID must be a non-empty string.")

        document = await self._get_or_create_document(
            document_id=document_id,
            tenant_id=tenant_id,
        )

        version = await self._create_document_version(document)

        chunk_ids: list[str] = []
        vector_storage_attempted = False
        version_ready = False

        try:
            # 1. Load source documents.
            load_kwargs: dict[str, Any] = {
                "source": source,
                "document_id": document.id,
            }
            if metadata is not None:
                load_kwargs["metadata"] = metadata
            documents = await self._load_documents(**load_kwargs)

            # 2. Preprocess documents (offload CPU work for large payloads).
            total_chars = sum(len(doc.content) for doc in documents)
            if total_chars >= 10_000 and self.preprocessors:
                processed_documents = await asyncio.to_thread(
                    self._preprocess_documents, documents
                )
            else:
                processed_documents = self._preprocess_documents(documents)

            # 3. Split documents into chunks (use async semantic batching when enabled).
            if getattr(self.chunker, "use_async_embeddings", False) is True and hasattr(
                self.chunker, "achunk"
            ):
                chunks = []
                for proc_doc in processed_documents:
                    chunks.extend(
                        await self.chunker.achunk(
                            proc_doc,
                            async_embed_fn=self.embedding_provider.embed_documents,
                        )
                    )
                if not chunks:
                    raise IngestionError("Chunking produced no chunks.")
            elif total_chars >= 10_000:
                chunks = await asyncio.to_thread(
                    self._chunk_documents, processed_documents
                )
            else:
                chunks = self._chunk_documents(processed_documents)

            chunk_ids = [f"{version.id}:{index}" for index in range(len(chunks))]

            # 4. Generate embeddings.
            embeddings = await self._embed_chunks(chunks)

            # 5. Store chunks in the vector database.
            vector_storage_attempted = True

            await self._store_chunks(
                chunks=chunks,
                embeddings=embeddings,
                tenant_id=document.tenant_id,
                version_id=version.id,
            )

            # 6. Mark the version READY.
            await self.metadata_store.mark_version_ready(
                document_id=document.id,
                version_id=version.id,
                tenant_id=document.tenant_id,
            )

            version_ready = True

            # 7. Activate the new version.
            activated_version = await self.metadata_store.activate_version(
                document_id=document.id,
                version_id=version.id,
                tenant_id=document.tenant_id,
            )

            content_hash = processed_documents[0].metadata.get("content_hash")
            redacted_count = sum(
                int(doc.metadata.get("redacted_count", 0))
                for doc in processed_documents
            )
            security_flagged = any(
                bool(doc.metadata.get("security_flagged", False))
                for doc in processed_documents
            )
            status = (
                activated_version.status.value
                if activated_version is not None and hasattr(activated_version, "status")
                else "active"
            )

            return IngestionResult(
                document_id=document.id,
                tenant_id=document.tenant_id,
                version_id=version.id,
                version_number=version.version_number,
                status=status,
                chunk_count=len(chunks),
                content_hash=content_hash,
                redacted_count=redacted_count,
                security_flagged=security_flagged,
            )

        except Exception as exc:
            if version_ready:
                raise

            if vector_storage_attempted and chunk_ids:
                try:
                    await self.vector_store.delete(
                        ids=chunk_ids,
                        tenant_id=document.tenant_id,
                    )
                    if self.sparse_retriever is not None:
                        await self.sparse_retriever.delete(
                            ids=chunk_ids,
                            tenant_id=document.tenant_id,
                        )
                except Exception as cleanup_error:
                    exc.add_note(f"Vector cleanup failed: {cleanup_error!r}")

            try:
                await self.metadata_store.mark_version_failed(
                    document_id=document.id,
                    version_id=version.id,
                    tenant_id=document.tenant_id,
                )
            except Exception as failure_error:
                exc.add_note(
                    f"Failed to mark document version as FAILED: {failure_error!r}"
                )

            raise

    async def ingest(
        self,
        source: str | Path,
        document_id: str,
        tenant_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Ingest a document and return the number of stored chunks."""

        result = await self.ingest_document(
            source=source,
            document_id=document_id,
            tenant_id=tenant_id,
            metadata=metadata,
        )
        return result.chunk_count

    async def ingest_batch(
        self,
        items: Sequence[IngestionItem],
        tenant_id: str,
        max_concurrency: int = 4,
    ) -> BatchIngestionResult:
        """Ingest multiple documents concurrently with bounded parallelism."""

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise IngestionError("Tenant ID must be a non-empty string.")
        if (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency <= 0
        ):
            raise ValidationError("max_concurrency must be a positive integer.")
        if not items:
            raise ValidationError("At least one ingestion item must be provided.")

        semaphore = asyncio.Semaphore(max_concurrency)

        async def _ingest_one(item: IngestionItem) -> IngestionResult:
            async with semaphore:
                return await self.ingest_document(
                    source=item.source,
                    document_id=item.document_id,
                    tenant_id=tenant_id,
                    metadata=item.metadata,
                )

        outcomes = await asyncio.gather(
            *(_ingest_one(item) for item in items),
            return_exceptions=True,
        )

        results: list[IngestionResult] = []
        succeeded = 0
        failed = 0

        for item, outcome in zip(items, outcomes):
            if isinstance(outcome, Exception):
                failed += 1
                results.append(
                    IngestionResult(
                        document_id=item.document_id,
                        tenant_id=tenant_id,
                        version_id=None,
                        version_number=None,
                        status="failed",
                        chunk_count=0,
                        error=str(outcome),
                    )
                )
            else:
                succeeded += 1
                results.append(outcome)

        return BatchIngestionResult(
            total=len(items),
            succeeded=succeeded,
            failed=failed,
            results=results,
        )
