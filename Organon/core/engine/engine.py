
"""
ORGANON - Main Engine

Coordinates document ingestion, retrieval, security,
provider lifecycle, logging, and distributed tracing.
"""

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from core.cache.base import CacheProvider
from core.cache.semantic import SemanticCache
from core.chunking.base import Chunker
from core.chunking.registration import create_chunker, register_chunkers
from core.config.schema import (
    IngestionConfig,
    PipelineConfig,
    RetrievalConfig,
    TenantConfig,
)
from core.documents.base import DocumentLoader
from core.documents.registration import (
    create_document_loader,
    register_document_loaders,
    resolve_loader_name,
)
from core.embeddings.base import EmbeddingProvider
from core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConfigurationError,
    RetrievalError,
    SecurityError,
    ValidationError,
)
from core.evaluation.evaluators import EvaluationSuite
from core.evaluation.feedback import InMemoryFeedbackStore
from core.evaluation.models import EvaluationReport, UserFeedback
from core.generation.base import (
    DEFAULT_RAG_SYSTEM_PROMPT,
    GenerationChunk,
    GenerationRequest,
    LLMProvider,
)
from core.generation.models import QueryResult
from core.generation.output_validator import OutputValidator
from core.ingestion.models import (
    BatchIngestionResult,
    IngestionItem,
    IngestionResult,
)
from core.ingestion.pipeline import IngestionPipeline
from core.ingestion.preprocessors.base import Preprocessor
from core.ingestion.preprocessors.registration import (
    create_preprocessor,
    register_preprocessors,
)
from core.metadata.base import MetadataStore
from core.observability.logging.base import Logger
from core.observability.metrics.base import MetricsProvider
from core.observability.telemetry import CostEstimator, SecurityAnomalyDetector
from core.observability.tracing.base import Span, Tracer
from core.registry import Registry
from core.retrieval.base import Retriever
from core.retrieval.bm25 import BM25Retriever
from core.retrieval.context import ContextBuilder
from core.retrieval.guardrails import QueryGuardrail
from core.retrieval.registration import create_retriever, register_retrievers
from core.retrieval.rerankers.base import Reranker
from core.security.manager import SecurityManager
from core.security.resource_acl import ResourceAuthorizationProvider
from core.validation import validate_document_inputs, validate_query_input
from core.vectorstores.base import VectorStore, VectorSearchResult


class OrganonEngine:
    """Main orchestration engine for ORGANON."""

    _RESERVED_CALLER_METADATA = frozenset(
        {
            "tenant_id",
            "organon_document_id",
            "organon_document_text",
            "document_id",
            "version_id",
            "chunk_index",
        }
    )

    def __init__(
        self,
        security_manager: SecurityManager,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        metadata_store: MetadataStore | None = None,
        registry: Registry | None = None,
        ingestion_config: IngestionConfig | None = None,
        retrieval_config: RetrievalConfig | None = None,
        pipeline_config: PipelineConfig | None = None,
        tenant_configs: Mapping[str, TenantConfig] | None = None,
        llm_provider: LLMProvider | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: Reranker | None = None,
        retriever: Retriever | None = None,
        cache_provider: CacheProvider | None = None,
        context_builder: ContextBuilder | None = None,
        output_validator: OutputValidator | None = None,
        query_guardrail: QueryGuardrail | None = None,
        logger: Logger | None = None,
        tracer: Tracer | None = None,
        metrics: MetricsProvider | None = None,
        cost_estimator: CostEstimator | None = None,
        anomaly_detector: SecurityAnomalyDetector | None = None,
        evaluation_suite: EvaluationSuite | None = None,
        feedback_store: InMemoryFeedbackStore | None = None,
    ) -> None:
        self.security_manager = security_manager
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.metadata_store = metadata_store
        self.registry = registry
        self.ingestion_config = ingestion_config or IngestionConfig()
        self.retrieval_config = retrieval_config or RetrievalConfig()
        self.pipeline_config = pipeline_config or PipelineConfig()
        self.tenant_configs: dict[str, TenantConfig] = dict(tenant_configs or {})
        self.llm_provider = llm_provider
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        self.retriever = retriever
        self.cache_provider = cache_provider
        self.semantic_cache = (
            SemanticCache(
                cache_provider=cache_provider,
                similarity_threshold=self.retrieval_config.semantic_cache_threshold,
                ttl_seconds=self.retrieval_config.semantic_cache_ttl_seconds,
                max_entries_per_bucket=self.retrieval_config.semantic_cache_max_entries,
            )
            if cache_provider is not None and self.retrieval_config.semantic_cache_enabled
            else None
        )
        self.context_builder = context_builder or ContextBuilder(
            max_context_chars=self.retrieval_config.max_context_chars,
            min_relevance_score=self.retrieval_config.min_relevance_score,
        )
        self.output_validator = output_validator or OutputValidator()
        self.query_guardrail = query_guardrail or QueryGuardrail(
            strict_prompt_injection=self.retrieval_config.strict_prompt_injection
        )
        self.logger = logger
        self.tracer = tracer
        self.metrics = metrics
        self.cost_estimator = cost_estimator or CostEstimator()
        self.anomaly_detector = anomaly_detector or SecurityAnomalyDetector()
        self.evaluation_suite = evaluation_suite or EvaluationSuite()
        self.feedback_store = feedback_store or InMemoryFeedbackStore()

        # Track the engine's connection state.
        self._is_connected = False

        # Track providers that still need cleanup.
        self._providers_to_close = []

        # Prevent concurrent lifecycle operations.
        self._lifecycle_lock = asyncio.Lock()

    def _log(
        self,
        level: str,
        message: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Write a log message without interrupting core operations."""

        if self.logger is None:
            return

        try:
            log_method = getattr(self.logger, level)
            log_method(message, context=context)

        except Exception:
            # Observability failures must not interrupt core operations.
            pass

    def _metric_inc(
        self,
        name: str,
        value: float = 1.0,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        if self.metrics is None:
            return
        try:
            self.metrics.increment(name, value, tags=tags)
        except Exception:
            pass

    def _metric_hist(
        self,
        name: str,
        value: float,
        *,
        tags: dict[str, str] | None = None,
    ) -> None:
        if self.metrics is None:
            return
        try:
            self.metrics.record_histogram(name, value, tags=tags)
        except Exception:
            pass

    def _record_security_signal(self, event_kind: str, scope_key: str = "global") -> None:
        try:
            self._metric_inc(
                "organon.security.signal",
                tags={"kind": event_kind},
            )
            alert = self.anomaly_detector.record(event_kind, scope_key=scope_key)
            if alert is not None:
                self._metric_inc(
                    "organon.security.anomaly_detected",
                    tags={"kind": event_kind},
                )
                self._log(
                    "warning",
                    "Security anomaly threshold reached.",
                    context={
                        "event": "security.anomaly_detected",
                        "kind": event_kind,
                        "scope_key": scope_key,
                        "count": alert.count_in_window,
                        "threshold": alert.threshold,
                    },
                )
        except Exception:
            pass

    @contextmanager
    def _trace(
        self,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Span | None]:
        """Create a tracing span without interrupting core operations."""

        # Continue normally when tracing is disabled.
        if self.tracer is None:
            yield None
            return

        # Attempt to create and activate the tracing context.
        try:
            span_context = self.tracer.start_as_current_span(
                name,
                attributes=attributes,
            )

            span = span_context.__enter__()

        except Exception:
            # Tracing initialization must not break core operations.
            yield None
            return

        try:
            yield span

        except BaseException as operation_error:
            # Notify the tracing provider about the operation failure.
            try:
                span_context.__exit__(
                    type(operation_error),
                    operation_error,
                    operation_error.__traceback__,
                )

            except Exception:
                # Preserve the original operation exception.
                pass

            raise

        else:
            # Finish the span after successful execution.
            try:
                span_context.__exit__(None, None, None)

            except Exception:
                # Ignore tracing cleanup failures.
                pass

    async def connect(self) -> None:
        """Initialize all providers required by the engine."""

        async with self._lifecycle_lock:

            # Avoid connecting providers more than once.
            if self._is_connected:
                return

            # Prevent startup while previous cleanup is incomplete.
            if self._providers_to_close:
                raise RuntimeError(
                    "Cannot connect while provider cleanup is pending. "
                    "Call close() first."
                )

            attempted_providers = []

            try:
                # Initialize the vector store first.
                attempted_providers.append(self.vector_store)
                await self.vector_store.connect()

                # Initialize the embedding provider next.
                attempted_providers.append(self.embedding_provider)
                await self.embedding_provider.connect()

                # Initialize optional reranker, LLM, and cache providers when configured.
                if self.reranker is not None:
                    attempted_providers.append(self.reranker)
                    await self.reranker.connect()

                if self.llm_provider is not None:
                    attempted_providers.append(self.llm_provider)
                    await self.llm_provider.connect()

                if self.cache_provider is not None:
                    attempted_providers.append(self.cache_provider)
                    await self.cache_provider.connect()

                # Track providers in reverse initialization order.
                self._providers_to_close = list(reversed(attempted_providers))

                self._is_connected = True

            except BaseException as exc:

                # Roll back all providers that were attempted.
                for provider in reversed(attempted_providers):

                    try:
                        await provider.close()

                    except BaseException as cleanup_error:

                        # Preserve providers that still need cleanup.
                        self._providers_to_close.append(provider)

                        # Preserve the original startup exception.
                        exc.add_note(
                            f"Provider cleanup failed: {cleanup_error}"
                        )

                self._is_connected = False

                # Re-raise the original exception, including cancellation.
                raise

    async def close(self) -> None:
        """Release all resources used by the engine."""

        async with self._lifecycle_lock:

            # Nothing to close if no providers need cleanup.
            if not self._providers_to_close:
                return

            remaining_providers = []
            errors = []

            # Close providers in reverse initialization order.
            for provider in self._providers_to_close:
                try:
                    await provider.close()

                except Exception as exc:
                    # Record the failure and retain the provider for retry.
                    errors.append(exc)
                    remaining_providers.append(provider)

            # Keep only providers whose cleanup failed.
            self._providers_to_close = remaining_providers

            # The engine is disconnected after shutdown is attempted.
            self._is_connected = False

            # Report cleanup errors without hiding additional failures.
            if errors:
                first_error = errors[0]

                for error in errors[1:]:
                    first_error.add_note(
                        f"Additional cleanup failure: {error}"
                    )

                raise first_error

    async def store_documents(
        self,
        credentials: dict[str, Any],
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        """Authorize, validate, embed, and securely store documents."""

        self._log(
            "info",
            "Document ingestion started.",
            context={
                "event": "document_ingestion.started",
                "document_count": len(documents),
            },
        )

        try:
            # Trace the complete document ingestion operation.
            with self._trace(
                "document_ingestion",
                attributes={
                    "document_count": len(documents),
                },
            ):
                # Validate inputs before performing security checks.
                validate_document_inputs(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                )
                if metadatas is not None:
                    for metadata in metadatas:
                        reserved = self._RESERVED_CALLER_METADATA.intersection(
                            metadata.keys()
                        )
                        if reserved:
                            raise SecurityError(
                                f"Metadata contains reserved fields: {sorted(reserved)}"
                            )

                # Authenticate and authorize access to every document.
                security_context = await self.security_manager.authorize_resources(
                    credentials=credentials,
                    action="document:write",
                    resource_ids=ids,
                    resource_type="document",
                )

                # Generate embeddings only after authorization succeeds.
                vectors = await self.embedding_provider.embed_documents(
                    documents
                )

                # Store documents within the authenticated user's tenant.
                await self.vector_store.upsert(
                    ids=ids,
                    vectors=vectors,
                    documents=documents,
                    metadatas=metadatas,
                    tenant_id=security_context.tenant_id,
                )

                if self.bm25_retriever is not None:
                    await self.bm25_retriever.upsert(
                        ids=ids,
                        documents=documents,
                        metadatas=metadatas,
                        tenant_id=security_context.tenant_id,
                    )

            self._log(
                "info",
                "Document ingestion completed.",
                context={
                    "event": "document_ingestion.completed",
                    "document_count": len(documents),
                },
            )

        except Exception:
            self._log(
                "error",
                "Document ingestion failed.",
                context={
                    "event": "document_ingestion.failed",
                    "document_count": len(documents),
                },
            )

            raise

    def _has_resource_acl(self) -> bool:
        """Return True when resource-level authorization is configured."""

        resource_auth = getattr(self.security_manager, "resource_authorization", None)
        if isinstance(self.security_manager, SecurityManager):
            return resource_auth is not None
        return isinstance(resource_auth, ResourceAuthorizationProvider)

    @staticmethod
    def _extract_resource_id(result: VectorSearchResult) -> str:
        """Extract the authoritative document ID for ACL evaluation."""

        doc_id = result.metadata.get("document_id") if isinstance(result.metadata, dict) else None
        if isinstance(doc_id, str) and doc_id.strip():
            return doc_id
        if isinstance(result.id, str) and result.id.strip():
            return result.id
        raise AuthorizationError(
            "Retrieved chunk is missing resource identity for ACL verification."
        )

    async def _filter_active_versions(
        self,
        tenant_id: str,
        results: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        """Exclude chunks belonging to archived or failed document versions concurrently."""

        if (
            self.metadata_store is None
            or not self.retrieval_config.enforce_version_check
            or not results
        ):
            return results

        unique_doc_ids: list[str] = []
        seen_doc_ids: set[str] = set()

        for result in results:
            metadata = result.metadata if isinstance(result.metadata, dict) else {}
            if metadata.get("version_id") is None:
                continue
            document_id = metadata.get("document_id")
            if isinstance(document_id, str) and document_id.strip() and document_id not in seen_doc_ids:
                seen_doc_ids.add(document_id)
                unique_doc_ids.append(document_id)

        doc_cache: dict[str, Any] = {}
        if unique_doc_ids:
            fetched_docs = await asyncio.gather(
                *(
                    self.metadata_store.get_document(
                        document_id=doc_id,
                        tenant_id=tenant_id,
                    )
                    for doc_id in unique_doc_ids
                )
            )
            doc_cache = dict(zip(unique_doc_ids, fetched_docs))

        active_results: list[VectorSearchResult] = []
        for result in results:
            metadata = result.metadata if isinstance(result.metadata, dict) else {}
            version_id = metadata.get("version_id")
            if version_id is None:
                active_results.append(result)
                continue

            document_id = metadata.get("document_id")
            if not isinstance(document_id, str) or not document_id.strip():
                continue

            doc_record = doc_cache.get(document_id)
            if doc_record is not None and doc_record.current_version_id == version_id:
                active_results.append(result)

        return active_results

    @staticmethod
    def _deduplicate_results(results: list[VectorSearchResult]) -> list[VectorSearchResult]:
        """Deduplicate candidate chunks by normalized text before reranking."""

        seen: set[str] = set()
        deduped: list[VectorSearchResult] = []
        for item in results:
            normalized = " ".join(item.document.split())
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(item)
        return deduped

    async def _filter_authorized_results(
        self,
        security_context: Any,
        results: list[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        """Enforce Resource-ACL filtering when ResourceAuthorizationProvider is active."""

        if not self._has_resource_acl():
            return results

        if not results:
            return []

        resource_ids: list[str] = []
        result_resource_pairs: list[tuple[VectorSearchResult, str]] = []

        for result in results:
            resource_id = self._extract_resource_id(result)
            result_resource_pairs.append((result, resource_id))
            resource_ids.append(resource_id)

        try:
            authorized_ids = await self.security_manager.filter_authorized_resources(
                security_context=security_context,
                action="document:read",
                resource_ids=resource_ids,
                resource_type="document",
            )
        except AuthorizationError:
            raise
        except Exception as exc:
            raise AuthorizationError(
                "Resource-level authorization verification failed during retrieval."
            ) from exc

        return [
            result
            for result, resource_id in result_resource_pairs
            if resource_id in authorized_ids
        ]

    async def _get_or_embed_query(
        self,
        query_text: str,
        tenant_id: str,
    ) -> list[float]:
        """Generate or retrieve a tenant-scoped cached query embedding."""

        query_vector: list[float] | None = None
        cache_key: str | None = None
        if self.cache_provider is not None:
            digest = hashlib.sha256(query_text.encode("utf-8")).hexdigest()
            cache_key = f"qemb:{digest}"
            try:
                cached_vec = await self.cache_provider.get(
                    cache_key,
                    tenant_id=tenant_id,
                )
                if isinstance(cached_vec, list):
                    query_vector = cached_vec
            except Exception:
                query_vector = None

        if query_vector is None:
            query_vector = await self.embedding_provider.embed_query(query_text)
            if self.cache_provider is not None and cache_key is not None:
                try:
                    await self.cache_provider.set(
                        cache_key,
                        query_vector,
                        tenant_id=tenant_id,
                    )
                except Exception:
                    pass

        return query_vector

    def _get_tenant_config(self, tenant_id: str) -> TenantConfig | None:
        """Return tenant-specific overrides when configured."""

        return self.tenant_configs.get(tenant_id)

    def _build_context_builder_for_tenant(self, tenant_id: str) -> ContextBuilder:
        tenant_cfg = self._get_tenant_config(tenant_id)
        if tenant_cfg is not None and tenant_cfg.min_relevance_score is not None:
            return ContextBuilder(
                max_context_chars=self.retrieval_config.max_context_chars,
                min_relevance_score=tenant_cfg.min_relevance_score,
            )
        return self.context_builder

    async def _retrieve_with_context(
        self,
        credentials: dict[str, Any],
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        *,
        rerank_depth: int | None = None,
        reranker_top_n: int | None = None,
    ) -> tuple[Any, str, list[float], list[VectorSearchResult]]:
        """Authenticate, authorize, embed, retrieve, filter, and rerank."""

        security_context = await self.security_manager.authorize(
            credentials=credentials,
            action="document:read",
        )
        tenant_cfg = self._get_tenant_config(security_context.tenant_id)

        resolved_top_k = (
            top_k
            if top_k is not None
            else (
                tenant_cfg.default_top_k
                if tenant_cfg is not None and tenant_cfg.default_top_k is not None
                else self.retrieval_config.default_top_k
            )
        )

        validate_query_input(
            query=query,
            top_k=resolved_top_k,
            filters=filters,
        )
        for opt_name, opt_val in (
            ("rerank_depth", rerank_depth),
            ("reranker_top_n", reranker_top_n),
        ):
            if opt_val is not None and (
                isinstance(opt_val, bool) or not isinstance(opt_val, int) or opt_val <= 0
            ):
                raise ValidationError(f"{opt_name} must be a positive integer.")

        guardrail_result = self.query_guardrail.validate(query)
        if guardrail_result.flagged:
            self._log(
                "warning",
                "Query flagged by input guardrail.",
                context={
                    "event": "document_retrieval.guardrail_flagged",
                    "flags": list(guardrail_result.flags),
                },
            )
            self._record_security_signal(
                "prompt_injection_flagged",
                scope_key=security_context.tenant_id,
            )

        query_vector = await self._get_or_embed_query(
            guardrail_result.query,
            security_context.tenant_id,
        )

        effective_rerank_depth = (
            rerank_depth
            if rerank_depth is not None
            else (
                tenant_cfg.rerank_depth
                if tenant_cfg is not None and tenant_cfg.rerank_depth is not None
                else self.retrieval_config.rerank_depth
            )
        )
        effective_rerank_top_n = (
            reranker_top_n
            if reranker_top_n is not None
            else (
                tenant_cfg.reranker_top_n
                if tenant_cfg is not None and tenant_cfg.reranker_top_n is not None
                else (self.retrieval_config.reranker_top_n or resolved_top_k)
            )
        )

        needs_oversample = (
            self.metadata_store is not None
            or self._has_resource_acl()
            or self.reranker is not None
        )
        fetch_k = (
            max(
                resolved_top_k * self.retrieval_config.oversample_factor,
                effective_rerank_depth or 0,
            )
            if needs_oversample
            else resolved_top_k
        )

        if self.retriever is not None:
            active_retriever = self.retriever
        else:
            registry = self._get_or_create_ingestion_registry()
            if "dense" not in registry.list_providers("retriever"):
                register_retrievers(registry)
            mode = self.retrieval_config.mode
            if mode == "hybrid" and self.bm25_retriever is None:
                mode = "dense"
            active_retriever = create_retriever(
                registry=registry,
                provider=mode,
                vector_store=self.vector_store,
                sparse_retriever=self.bm25_retriever,
            )

        retrieve_coro = active_retriever.retrieve(
            guardrail_result.query,
            query_vector=query_vector,
            top_k=fetch_k,
            filters=filters,
            tenant_id=security_context.tenant_id,
        )

        timeout = self.retrieval_config.retrieval_timeout_seconds
        if timeout is not None:
            try:
                results = await asyncio.wait_for(retrieve_coro, timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise RetrievalError(
                    f"Retrieval timed out after {timeout} seconds."
                ) from exc
        else:
            results = await retrieve_coro

        results = await self._filter_active_versions(
            security_context.tenant_id,
            results,
        )
        results = await self._filter_authorized_results(
            security_context,
            results,
        )

        if self.reranker is not None and results:
            if self.retrieval_config.deduplicate_before_rerank:
                results = self._deduplicate_results(results)
            if effective_rerank_depth is not None:
                results = results[:effective_rerank_depth]
            results = await self.reranker.rerank(
                guardrail_result.query,
                results,
                top_n=effective_rerank_top_n,
            )

        return (
            security_context,
            guardrail_result.query,
            query_vector,
            results[:resolved_top_k],
        )

    async def retrieve_documents(
        self,
        credentials: dict[str, Any],
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        *,
        rerank_depth: int | None = None,
        reranker_top_n: int | None = None,
    ) -> list[VectorSearchResult]:
        """Authenticate, authorize, and retrieve documents securely."""

        self._log(
            "info",
            "Document retrieval started.",
            context={
                "event": "document_retrieval.started",
                "top_k": top_k,
            },
        )

        try:
            with self._trace(
                "document_retrieval",
                attributes={
                    "top_k": top_k,
                },
            ):
                ret_start = time.perf_counter()
                _, _, _, results = await self._retrieve_with_context(
                    credentials=credentials,
                    query=query,
                    top_k=top_k,
                    filters=filters,
                    rerank_depth=rerank_depth,
                    reranker_top_n=reranker_top_n,
                )
                ret_latency_ms = (time.perf_counter() - ret_start) * 1000.0
                self._metric_hist("organon.retrieval.latency_ms", ret_latency_ms)
                self._metric_hist("organon.retrieval.result_count", float(len(results)))
                if results:
                    self._metric_hist("organon.retrieval.top_score", float(results[0].score))

            self._log(
                "info",
                "Document retrieval completed.",
                context={
                    "event": "document_retrieval.completed",
                    "top_k": top_k,
                    "result_count": len(results),
                },
            )

            return results

        except (AuthenticationError, AuthorizationError, SecurityError) as sec_exc:
            self._record_security_signal(type(sec_exc).__name__)
            self._log(
                "error",
                "Document retrieval failed.",
                context={
                    "event": "document_retrieval.failed",
                    "top_k": top_k,
                },
            )
            raise
        except Exception:
            self._log(
                "error",
                "Document retrieval failed.",
                context={
                    "event": "document_retrieval.failed",
                    "top_k": top_k,
                },
            )

            raise

    async def _verify_cached_result_security(
        self,
        security_context: Any,
        cached_result: QueryResult,
    ) -> bool:
        """Verify cached citations still pass active-version and Resource-ACL checks."""

        doc_ids: list[str] = []
        version_pairs: list[tuple[str, str]] = []
        seen_docs: set[str] = set()

        for citation in cached_result.citations:
            if citation.document_id not in seen_docs:
                seen_docs.add(citation.document_id)
                doc_ids.append(citation.document_id)
            if citation.version_id is not None:
                version_pairs.append((citation.document_id, citation.version_id))

        if (
            self.metadata_store is not None
            and self.retrieval_config.enforce_version_check
            and version_pairs
        ):
            unique_v_docs = list({doc_id for doc_id, _ in version_pairs})
            docs = await asyncio.gather(
                *(
                    self.metadata_store.get_document(
                        document_id=doc_id,
                        tenant_id=security_context.tenant_id,
                    )
                    for doc_id in unique_v_docs
                )
            )
            doc_map = dict(zip(unique_v_docs, docs))
            for doc_id, version_id in version_pairs:
                record = doc_map.get(doc_id)
                if record is None or record.current_version_id != version_id:
                    return False

        if self._has_resource_acl() and doc_ids:
            authorized_ids = await self.security_manager.filter_authorized_resources(
                security_context=security_context,
                action="document:read",
                resource_ids=doc_ids,
                resource_type="document",
            )
            if not all(doc_id in authorized_ids for doc_id in doc_ids):
                return False

        return True

    async def query(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        rerank_depth: int | None = None,
        reranker_top_n: int | None = None,
    ) -> QueryResult:
        """Execute the full RAG Retrieval and Generation Pipeline."""

        effective_top_k = (
            top_k if top_k is not None else self.retrieval_config.default_top_k
        )

        self._log(
            "info",
            "RAG query started.",
            context={
                "event": "rag_query.started",
                "top_k": effective_top_k,
            },
        )

        query_start = time.perf_counter()

        try:
            with self._trace(
                "rag_query",
                attributes={"top_k": effective_top_k},
            ):
                # Check semantic cache after auth + guardrail + query embedding.
                if self.semantic_cache is not None and system_prompt is None:
                    security_context = await self.security_manager.authorize(
                        credentials=credentials,
                        action="document:read",
                    )
                    validate_query_input(query=query, top_k=effective_top_k, filters=filters)
                    scrubbed_query = self.query_guardrail.validate(query).query
                    query_vec = await self._get_or_embed_query(
                        scrubbed_query,
                        security_context.tenant_id,
                    )
                    principal_scope = SemanticCache.build_principal_scope(
                        security_context,
                        include_user_id=self._has_resource_acl(),
                    )
                    cached = await self.semantic_cache.lookup(
                        query_vec,
                        tenant_id=security_context.tenant_id,
                        principal_scope=principal_scope,
                        filters=filters,
                        top_k=effective_top_k,
                    )
                    if cached is not None and await self._verify_cached_result_security(
                        security_context,
                        cached,
                    ):
                        latency_ms = round((time.perf_counter() - query_start) * 1000.0, 3)
                        self._metric_inc("organon.cache.semantic_hit")
                        self._metric_hist("organon.query.latency_ms", latency_ms)
                        self._log(
                            "info",
                            "RAG query served from semantic cache.",
                            context={"event": "rag_query.semantic_cache_hit"},
                        )
                        return QueryResult(
                            answer=cached.answer,
                            citations=cached.citations,
                            retrieved_chunks=cached.retrieved_chunks,
                            sufficient_context=cached.sufficient_context,
                            model=cached.model,
                            usage=cached.usage,
                            warnings=cached.warnings,
                            insufficiency_reason=cached.insufficiency_reason,
                            retrieval_count=cached.retrieval_count,
                            top_score=cached.top_score,
                            latency_ms=latency_ms,
                            estimated_cost_usd=0.0,
                        )

                ret_start = time.perf_counter()
                (
                    security_context,
                    scrubbed_query,
                    query_vector,
                    retrieved_chunks,
                ) = await self._retrieve_with_context(
                    credentials=credentials,
                    query=query,
                    top_k=top_k,
                    filters=filters,
                    rerank_depth=rerank_depth,
                    reranker_top_n=reranker_top_n,
                )
                ret_latency_ms = (time.perf_counter() - ret_start) * 1000.0
                self._metric_hist("organon.retrieval.latency_ms", ret_latency_ms)
                self._metric_hist("organon.retrieval.result_count", float(len(retrieved_chunks)))

                built_context = self._build_context_builder_for_tenant(
                    security_context.tenant_id
                ).build(retrieved_chunks)
                self._metric_hist("organon.retrieval.top_score", float(built_context.top_score))

                if not built_context.sufficient_context:
                    latency_ms = round((time.perf_counter() - query_start) * 1000.0, 3)
                    self._metric_inc("organon.query.insufficient_context")
                    self._metric_hist("organon.query.latency_ms", latency_ms)
                    warnings = (
                        [built_context.insufficiency_reason]
                        if built_context.insufficiency_reason
                        else []
                    )
                    result = QueryResult(
                        answer=self.retrieval_config.insufficient_context_message,
                        citations=[],
                        retrieved_chunks=list(retrieved_chunks),
                        sufficient_context=False,
                        model=None,
                        usage=None,
                        warnings=warnings,
                        insufficiency_reason=built_context.insufficiency_reason,
                        retrieval_count=len(retrieved_chunks),
                        top_score=built_context.top_score,
                        latency_ms=latency_ms,
                        estimated_cost_usd=0.0,
                    )

                    self._log(
                        "info",
                        "RAG query returned safe insufficient-context response.",
                        context={
                            "event": "rag_query.insufficient_context",
                            "retrieval_count": len(retrieved_chunks),
                            "top_score": built_context.top_score,
                        },
                    )
                    return result

                if self.llm_provider is None:
                    raise ConfigurationError(
                        "LLMProvider must be configured to generate RAG responses."
                    )

                tenant_cfg = self._get_tenant_config(security_context.tenant_id)
                resolved_system_prompt = (
                    system_prompt
                    or (tenant_cfg.system_prompt if tenant_cfg is not None else None)
                    or self.pipeline_config.default_system_prompt
                    or DEFAULT_RAG_SYSTEM_PROMPT
                )
                resolved_temperature = (
                    temperature
                    if temperature is not None
                    else (
                        tenant_cfg.temperature
                        if tenant_cfg is not None and tenant_cfg.temperature is not None
                        else self.pipeline_config.default_temperature
                    )
                )
                resolved_max_tokens = (
                    max_tokens
                    if max_tokens is not None
                    else (
                        tenant_cfg.max_tokens
                        if tenant_cfg is not None and tenant_cfg.max_tokens is not None
                        else self.pipeline_config.default_max_tokens
                    )
                )

                request = GenerationRequest(
                    query=scrubbed_query,
                    context=built_context.context_text,
                    system_prompt=resolved_system_prompt,
                    temperature=resolved_temperature,
                    max_tokens=resolved_max_tokens,
                )
                llm_response = await self.llm_provider.generate(request)
                validation = self.output_validator.validate(
                    llm_response.content,
                    built_context,
                )
                estimated_cost = self.cost_estimator.estimate_usd(
                    llm_response.model,
                    llm_response.usage,
                )
                latency_ms = round((time.perf_counter() - query_start) * 1000.0, 3)

                self._metric_hist("organon.query.latency_ms", latency_ms)
                if llm_response.usage is not None:
                    self._metric_inc(
                        "organon.llm.prompt_tokens",
                        float(llm_response.usage.prompt_tokens),
                        tags={"model": llm_response.model},
                    )
                    self._metric_inc(
                        "organon.llm.completion_tokens",
                        float(llm_response.usage.completion_tokens),
                        tags={"model": llm_response.model},
                    )
                    self._metric_inc(
                        "organon.llm.total_tokens",
                        float(llm_response.usage.total_tokens),
                        tags={"model": llm_response.model},
                    )
                self._metric_inc(
                    "organon.llm.estimated_cost_usd",
                    estimated_cost,
                    tags={"model": llm_response.model},
                )

                result = QueryResult(
                    answer=validation.answer,
                    citations=validation.citations,
                    retrieved_chunks=built_context.used_results,
                    sufficient_context=True,
                    model=llm_response.model,
                    usage=llm_response.usage,
                    warnings=validation.warnings,
                    insufficiency_reason=None,
                    retrieval_count=len(retrieved_chunks),
                    top_score=built_context.top_score,
                    latency_ms=latency_ms,
                    estimated_cost_usd=estimated_cost,
                )

                if self.semantic_cache is not None and system_prompt is None:
                    principal_scope = SemanticCache.build_principal_scope(
                        security_context,
                        include_user_id=self._has_resource_acl(),
                    )
                    await self.semantic_cache.store(
                        query_vector,
                        result,
                        tenant_id=security_context.tenant_id,
                        principal_scope=principal_scope,
                        filters=filters,
                        top_k=effective_top_k,
                    )

            self._log(
                "info",
                "RAG query completed.",
                context={
                    "event": "rag_query.completed",
                    "retrieval_count": len(retrieved_chunks),
                    "citation_count": len(result.citations),
                    "latency_ms": latency_ms,
                    "estimated_cost_usd": estimated_cost,
                },
            )
            return result

        except (AuthenticationError, AuthorizationError, SecurityError) as sec_exc:
            self._record_security_signal(type(sec_exc).__name__)
            self._log(
                "error",
                "RAG query failed.",
                context={
                    "event": "rag_query.failed",
                    "top_k": effective_top_k,
                },
            )
            raise
        except Exception:
            self._log(
                "error",
                "RAG query failed.",
                context={
                    "event": "rag_query.failed",
                    "top_k": effective_top_k,
                },
            )
            raise

    async def stream_query(
        self,
        credentials: dict[str, Any],
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        rerank_depth: int | None = None,
        reranker_top_n: int | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        """Stream a grounded RAG response with cross-chunk sanitization and citations."""

        effective_top_k = (
            top_k if top_k is not None else self.retrieval_config.default_top_k
        )

        self._log(
            "info",
            "RAG stream query started.",
            context={
                "event": "rag_stream_query.started",
                "top_k": effective_top_k,
            },
        )

        try:
            with self._trace(
                "rag_stream_query",
                attributes={"top_k": effective_top_k},
            ):
                (
                    security_context,
                    scrubbed_query,
                    _,
                    retrieved_chunks,
                ) = await self._retrieve_with_context(
                    credentials=credentials,
                    query=query,
                    top_k=top_k,
                    filters=filters,
                    rerank_depth=rerank_depth,
                    reranker_top_n=reranker_top_n,
                )
                built_context = self._build_context_builder_for_tenant(
                    security_context.tenant_id
                ).build(retrieved_chunks)

                if not built_context.sufficient_context:
                    self._log(
                        "info",
                        "RAG stream query returned safe insufficient-context response.",
                        context={
                            "event": "rag_stream_query.insufficient_context",
                            "retrieval_count": len(retrieved_chunks),
                            "top_score": built_context.top_score,
                        },
                    )
                    yield GenerationChunk(
                        delta=self.retrieval_config.insufficient_context_message,
                        finish_reason="insufficient_context",
                    )
                    return

                if self.llm_provider is None:
                    raise ConfigurationError(
                        "LLMProvider must be configured to stream RAG responses."
                    )

                tenant_cfg = self._get_tenant_config(security_context.tenant_id)
                resolved_system_prompt = (
                    system_prompt
                    or (tenant_cfg.system_prompt if tenant_cfg is not None else None)
                    or self.pipeline_config.default_system_prompt
                    or DEFAULT_RAG_SYSTEM_PROMPT
                )
                resolved_temperature = (
                    temperature
                    if temperature is not None
                    else (
                        tenant_cfg.temperature
                        if tenant_cfg is not None and tenant_cfg.temperature is not None
                        else self.pipeline_config.default_temperature
                    )
                )
                resolved_max_tokens = (
                    max_tokens
                    if max_tokens is not None
                    else (
                        tenant_cfg.max_tokens
                        if tenant_cfg is not None and tenant_cfg.max_tokens is not None
                        else self.pipeline_config.default_max_tokens
                    )
                )

                request = GenerationRequest(
                    query=scrubbed_query,
                    context=built_context.context_text,
                    system_prompt=resolved_system_prompt,
                    temperature=resolved_temperature,
                    max_tokens=resolved_max_tokens,
                )

                sanitizer = self.output_validator.create_stream_sanitizer()
                last_finish_reason: str | None = None
                last_usage = None

                async for chunk in self.llm_provider.stream(request):
                    if chunk.finish_reason is not None:
                        last_finish_reason = chunk.finish_reason
                    if chunk.usage is not None:
                        last_usage = chunk.usage
                    emitted = sanitizer.push(chunk.delta)
                    if emitted:
                        yield GenerationChunk(delta=emitted)

                tail = sanitizer.flush()
                yield GenerationChunk(
                    delta=tail,
                    finish_reason=last_finish_reason or "stop",
                    usage=last_usage,
                    citations=tuple(built_context.citations),
                )

            self._log(
                "info",
                "RAG stream query completed.",
                context={
                    "event": "rag_stream_query.completed",
                    "retrieval_count": len(retrieved_chunks),
                },
            )
        except Exception:
            self._log(
                "error",
                "RAG stream query failed.",
                context={
                    "event": "rag_stream_query.failed",
                    "top_k": effective_top_k,
                },
            )
            raise

    def _get_or_create_ingestion_registry(self) -> Registry:
        """Return the engine registry or create one with default ingestion providers."""

        if self.registry is not None:
            return self.registry

        registry = Registry()
        register_document_loaders(registry)
        register_chunkers(registry)
        register_preprocessors(registry)
        self.registry = registry
        return registry

    def _resolve_loader(
        self,
        source: str | Path,
        loader: str | DocumentLoader | None,
    ) -> DocumentLoader:
        """Resolve an explicit, configured, or source-inferred DocumentLoader."""

        if isinstance(loader, DocumentLoader):
            return loader

        registry = self._get_or_create_ingestion_registry()

        if isinstance(loader, str):
            loader_name = loader
        elif self.ingestion_config.default_loader is not None:
            loader_name = self.ingestion_config.default_loader
        else:
            loader_name = resolve_loader_name(source)

        return create_document_loader(registry=registry, provider=loader_name)

    def _resolve_chunker(
        self,
        chunker: str | Chunker | None,
        *,
        tenant_id: str | None = None,
    ) -> Chunker:
        """Resolve an explicit, tenant-configured, or global Chunker."""

        if isinstance(chunker, Chunker):
            return chunker

        registry = self._get_or_create_ingestion_registry()

        if isinstance(chunker, str):
            return create_chunker(registry=registry, provider=chunker)

        tenant_cfg = self._get_tenant_config(tenant_id) if tenant_id else None
        chunker_cfg = (
            tenant_cfg.chunker
            if tenant_cfg is not None and tenant_cfg.chunker is not None
            else self.ingestion_config.chunker
        )
        return create_chunker(
            registry=registry,
            provider=chunker_cfg.provider,
            config=chunker_cfg.config,
        )

    def _resolve_preprocessors(
        self,
        preprocessors: Sequence[Preprocessor] | None,
        *,
        tenant_id: str | None = None,
    ) -> list[Preprocessor]:
        """Resolve explicit, tenant-configured, or global preprocessors."""

        if preprocessors is not None:
            return list(preprocessors)

        registry = self._get_or_create_ingestion_registry()
        tenant_cfg = self._get_tenant_config(tenant_id) if tenant_id else None
        names = (
            tenant_cfg.preprocessors
            if tenant_cfg is not None and tenant_cfg.preprocessors is not None
            else self.ingestion_config.preprocessors
        )
        return [
            create_preprocessor(registry=registry, provider=name)
            for name in names
        ]

    def _build_ingestion_pipeline(
        self,
        *,
        source: str | Path,
        loader: str | DocumentLoader | None = None,
        chunker: str | Chunker | None = None,
        preprocessors: Sequence[Preprocessor] | None = None,
        tenant_id: str | None = None,
    ) -> IngestionPipeline:
        """Construct an IngestionPipeline bound to the engine's providers."""

        if self.metadata_store is None:
            raise ConfigurationError(
                "MetadataStore must be configured to run the ingestion pipeline."
            )

        return IngestionPipeline(
            document_loader=self._resolve_loader(source=source, loader=loader),
            chunker=self._resolve_chunker(chunker=chunker, tenant_id=tenant_id),
            embedding_provider=self.embedding_provider,
            vector_store=self.vector_store,
            metadata_store=self.metadata_store,
            preprocessors=self._resolve_preprocessors(
                preprocessors, tenant_id=tenant_id
            ),
            sparse_retriever=self.bm25_retriever,
            embedding_batch_size=self.ingestion_config.embedding_batch_size,
            max_embedding_concurrency=self.ingestion_config.max_embedding_concurrency,
            upsert_batch_size=self.ingestion_config.upsert_batch_size,
        )

    async def ingest_document(
        self,
        credentials: dict[str, Any],
        source: str | Path,
        document_id: str,
        *,
        loader: str | DocumentLoader | None = None,
        chunker: str | Chunker | None = None,
        preprocessors: Sequence[Preprocessor] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Authorize and run the full versioned Data Ingestion Pipeline."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValidationError("Document ID must be a non-empty string.")

        self._log(
            "info",
            "Pipeline document ingestion started.",
            context={
                "event": "pipeline_ingestion.started",
                "document_id": document_id,
            },
        )

        try:
            with self._trace(
                "pipeline_ingestion",
                attributes={"document_id": document_id},
            ):
                security_context = await self.security_manager.authorize_resources(
                    credentials=credentials,
                    action="document:write",
                    resource_ids=[document_id],
                    resource_type="document",
                )

                pipeline = self._build_ingestion_pipeline(
                    source=source,
                    loader=loader,
                    chunker=chunker,
                    preprocessors=preprocessors,
                    tenant_id=security_context.tenant_id,
                )

                result = await pipeline.ingest_document(
                    source=source,
                    document_id=document_id,
                    tenant_id=security_context.tenant_id,
                    metadata=metadata,
                )

                if self.semantic_cache is not None:
                    await self.semantic_cache.invalidate_tenant(security_context.tenant_id)

            self._log(
                "info",
                "Pipeline document ingestion completed.",
                context={
                    "event": "pipeline_ingestion.completed",
                    "document_id": document_id,
                    "chunk_count": result.chunk_count,
                },
            )

            return result

        except Exception:
            self._log(
                "error",
                "Pipeline document ingestion failed.",
                context={
                    "event": "pipeline_ingestion.failed",
                    "document_id": document_id,
                },
            )
            raise

    async def ingest_documents_batch(
        self,
        credentials: dict[str, Any],
        items: Sequence[IngestionItem],
        *,
        loader: str | DocumentLoader | None = None,
        chunker: str | Chunker | None = None,
        preprocessors: Sequence[Preprocessor] | None = None,
        max_concurrency: int | None = None,
    ) -> BatchIngestionResult:
        """Authorize and ingest multiple documents in parallel with bounded concurrency."""

        if not items or not all(isinstance(item, IngestionItem) for item in items):
            raise ValidationError("Items must be a non-empty sequence of IngestionItem instances.")

        if self.metadata_store is None:
            raise ConfigurationError(
                "MetadataStore must be configured to run the ingestion pipeline."
            )

        concurrency = (
            max_concurrency
            if max_concurrency is not None
            else self.ingestion_config.max_concurrency
        )
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0:
            raise ValidationError("max_concurrency must be a positive integer.")

        document_ids = [item.document_id for item in items]

        self._log(
            "info",
            "Batch pipeline ingestion started.",
            context={
                "event": "batch_pipeline_ingestion.started",
                "document_count": len(items),
            },
        )

        try:
            with self._trace(
                "batch_pipeline_ingestion",
                attributes={"document_count": len(items)},
            ):
                security_context = await self.security_manager.authorize_resources(
                    credentials=credentials,
                    action="document:write",
                    resource_ids=document_ids,
                    resource_type="document",
                )

                resolved_chunker = self._resolve_chunker(
                    chunker=chunker,
                    tenant_id=security_context.tenant_id,
                )
                resolved_preprocessors = self._resolve_preprocessors(
                    preprocessors,
                    tenant_id=security_context.tenant_id,
                )
                semaphore = asyncio.Semaphore(concurrency)

                async def _run_item(item: IngestionItem) -> IngestionResult:
                    async with semaphore:
                        pipeline = IngestionPipeline(
                            document_loader=self._resolve_loader(
                                source=item.source,
                                loader=loader,
                            ),
                            chunker=resolved_chunker,
                            embedding_provider=self.embedding_provider,
                            vector_store=self.vector_store,
                            metadata_store=self.metadata_store,
                            preprocessors=resolved_preprocessors,
                            sparse_retriever=self.bm25_retriever,
                            embedding_batch_size=self.ingestion_config.embedding_batch_size,
                            max_embedding_concurrency=self.ingestion_config.max_embedding_concurrency,
                            upsert_batch_size=self.ingestion_config.upsert_batch_size,
                        )
                        return await pipeline.ingest_document(
                            source=item.source,
                            document_id=item.document_id,
                            tenant_id=security_context.tenant_id,
                            metadata=item.metadata,
                        )

                outcomes = await asyncio.gather(
                    *(_run_item(item) for item in items),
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
                                tenant_id=security_context.tenant_id,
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

                batch_result = BatchIngestionResult(
                    total=len(items),
                    succeeded=succeeded,
                    failed=failed,
                    results=results,
                )

                if self.semantic_cache is not None and succeeded > 0:
                    await self.semantic_cache.invalidate_tenant(security_context.tenant_id)

            self._log(
                "info",
                "Batch pipeline ingestion completed.",
                context={
                    "event": "batch_pipeline_ingestion.completed",
                    "document_count": len(items),
                    "succeeded": succeeded,
                    "failed": failed,
                },
            )

            return batch_result

        except Exception:
            self._log(
                "error",
                "Batch pipeline ingestion failed.",
                context={
                    "event": "batch_pipeline_ingestion.failed",
                    "document_count": len(items),
                },
            )
            raise

    def evaluate_query_result(
        self,
        query: str,
        result: QueryResult,
        *,
        expected_answer: str | None = None,
        expected_document_ids: tuple[str, ...] = (),
    ) -> EvaluationReport:
        """Evaluate a QueryResult for retrieval relevance, groundedness, and citations."""

        report = self.evaluation_suite.evaluate_query_result(
            query=query,
            result=result,
            expected_answer=expected_answer,
            expected_document_ids=expected_document_ids,
        )
        self._metric_hist("organon.evaluation.overall_score", report.overall_score)
        for metric in report.metrics:
            self._metric_hist(
                "organon.evaluation.metric_score",
                metric.score,
                tags={"metric": metric.name},
            )
        return report

    async def record_feedback(
        self,
        credentials: dict[str, Any],
        query: str,
        answer: str,
        rating: int,
        *,
        comment: str | None = None,
        citations: Sequence[Any] = (),
    ) -> UserFeedback:
        """Authenticate the user and store tenant-scoped feedback on a RAG response."""

        security_context = await self.security_manager.authorize(
            credentials=credentials,
            action="document:read",
        )
        feedback = UserFeedback(
            query=query,
            answer=answer,
            rating=rating,
            tenant_id=security_context.tenant_id,
            user_id=security_context.user_id,
            comment=comment,
            citations=tuple(citations),
        )
        stored = await self.feedback_store.submit(feedback)
        self._metric_inc(
            "organon.feedback.submitted",
            tags={"rating": str(rating)},
        )
        return stored
