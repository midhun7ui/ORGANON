
"""
ORGANON - Application Manager

Handles application initialization and component lifecycle.
"""

import inspect
from pathlib import Path
from typing import Any

from core.config.loader import load_config
from core.config.schema import OrganonConfig
from core.exceptions import ConfigurationError
from core.registry import Registry
from core.security.manager import SecurityManager

from core.engine.engine import OrganonEngine

from core.metadata.base import MetadataStore
from core.metadata.registration import (
    create_metadata_store,
    register_metadata_stores,
)

from core.vectorstores.registration import (
    create_vector_store,
    register_vector_stores,
)

from core.embeddings.registration import (
    create_embedding_provider,
    register_embedding_providers,
)

from core.documents.registration import register_document_loaders
from core.chunking.registration import register_chunkers
from core.ingestion.preprocessors.registration import register_preprocessors
from core.cache.registration import (
    create_cache_provider,
    register_cache_providers,
)
from core.retrieval.bm25 import BM25Retriever
from core.retrieval.guardrails import QueryGuardrail
from core.retrieval.registration import register_retrievers
from core.retrieval.rerankers.registration import (
    create_reranker,
    register_rerankers,
)
from core.generation.registration import (
    create_llm_provider,
    register_llm_providers,
)
from core.security.audit import SecurityAuditLogger
from core.security.registration import (
    create_authentication_provider,
    create_authorization_provider,
    create_resource_authorization_provider,
    register_security_providers,
)

from core.observability.manager import ObservabilityManager
from core.observability.logging.providers.register import (
    register_logging_providers,
)
from core.observability.metrics.providers.register import (
    register_metrics_providers,
)
from core.observability.tracing.providers.register import (
    register_tracing_providers,
)


class Organon:
    """Main application manager for ORGANON."""

    def __init__(
        self,
        config: OrganonConfig,
        security_manager: SecurityManager | None = None,
    ) -> None:
        config.validate()

        self.config = config
        self.security_manager = security_manager

        # Engine will be created during initialization.
        self.engine: OrganonEngine | None = None

        # Metadata store will be created during initialization.
        self.metadata_store: MetadataStore | None = None

        # Observability manager will be initialized with the application.
        self.observability_manager: ObservabilityManager | None = None

        # Track application lifecycle.
        self._initialized = False
        self._closed = False

        # Store created provider instances.
        self._providers: dict[str, Any] = {}

        # Registry manages available provider factories.
        self.registry = Registry()

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        security_manager: SecurityManager | None = None,
    ) -> "Organon":
        """Load configuration from a YAML file and construct an Organon app."""

        config = load_config(path)
        return cls(config=config, security_manager=security_manager)

    async def __aenter__(self) -> "Organon":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def _resolve_security_manager(self) -> SecurityManager:
        """Return explicit SecurityManager or build one from SecurityConfig."""

        if self.security_manager is not None:
            return self.security_manager

        sec_cfg = self.config.security
        if sec_cfg.authentication is None or sec_cfg.authorization is None:
            raise ConfigurationError(
                "SecurityManager or config.security.authentication/authorization must be provided."
            )

        authn = create_authentication_provider(
            self.registry,
            sec_cfg.authentication.provider,
            sec_cfg.authentication.config,
        )
        authz = create_authorization_provider(
            self.registry,
            sec_cfg.authorization.provider,
            sec_cfg.authorization.config,
        )
        resource_authz = (
            create_resource_authorization_provider(
                self.registry,
                sec_cfg.resource_authorization.provider,
                sec_cfg.resource_authorization.config,
            )
            if sec_cfg.resource_authorization is not None
            else None
        )
        self.security_manager = SecurityManager(
            authentication=authn,
            authorization=authz,
            resource_authorization=resource_authz,
        )
        return self.security_manager

    async def _cleanup_providers(self) -> list[Exception]:
        """Release resources held by initialized providers."""

        cleanup_errors = []

        # Clean up providers in reverse creation order.
        for provider in reversed(list(self._providers.values())):
            close = getattr(provider, "close", None)

            if not callable(close):
                continue

            try:
                result = close()

                if inspect.isawaitable(result):
                    await result

            except Exception as exc:
                cleanup_errors.append(exc)

        # Clear provider references after all cleanup attempts.
        self._providers.clear()

        return cleanup_errors

    async def initialize(self) -> None:
        """Initialize the ORGANON application."""

        # Prevent duplicate initialization.
        if self._initialized:
            return

        # Prevent initialization after shutdown.
        if self._closed:
            raise RuntimeError(
                "Cannot initialize a closed ORGANON application."
            )

        try:
            # Register available provider implementations.
            register_metadata_stores(self.registry)
            register_vector_stores(self.registry)
            register_embedding_providers(self.registry)

            # Register loaders, chunkers, preprocessors, retrievers, rerankers, LLMs, caches, and security.
            register_document_loaders(self.registry)
            register_chunkers(self.registry)
            register_preprocessors(self.registry)
            register_retrievers(self.registry)
            register_rerankers(self.registry)
            register_llm_providers(self.registry)
            register_cache_providers(self.registry)
            register_security_providers(self.registry)

            # Register logging, tracing, and metrics providers.
            register_logging_providers(self.registry)
            register_tracing_providers(self.registry)
            register_metrics_providers(self.registry)

            # Read provider configurations.
            metadata_store_config = self.config.metadata_store
            vector_store_config = self.config.vector_store
            embedding_config = self.config.embedding

            # Create metadata store instance.
            metadata_store = create_metadata_store(
                registry=self.registry,
                provider=metadata_store_config.provider,
                config=metadata_store_config.config,
            )

            self._providers["metadata_store"] = metadata_store
            self.metadata_store = metadata_store

            # Create vector store instance.
            vector_store = create_vector_store(
                registry=self.registry,
                provider=vector_store_config.provider,
                config=vector_store_config.config,
            )

            self._providers["vector_store"] = vector_store

            # Create embedding provider instance.
            embedding_provider = create_embedding_provider(
                registry=self.registry,
                provider=embedding_config.provider,
                config=embedding_config.config,
            )

            self._providers["embedding"] = embedding_provider

            # Connect to the metadata database.
            await metadata_store.connect()

            # Connect to the vector database.
            await vector_store.connect()

            # Initialize the embedding provider.
            await embedding_provider.connect()

            # Initialize optional reranker provider.
            reranker = None
            if self.config.retrieval.reranker is not None:
                reranker = create_reranker(
                    registry=self.registry,
                    provider=self.config.retrieval.reranker.provider,
                    config=self.config.retrieval.reranker.config,
                )
                self._providers["reranker"] = reranker
                await reranker.connect()

            # Initialize optional LLM provider.
            llm_provider = None
            if self.config.llm is not None:
                llm_provider = create_llm_provider(
                    registry=self.registry,
                    provider=self.config.llm.provider,
                    config=self.config.llm.config,
                )
                self._providers["llm"] = llm_provider
                await llm_provider.connect()

            # Initialize optional cache provider.
            cache_provider = None
            if self.config.cache is not None:
                cache_provider = create_cache_provider(
                    registry=self.registry,
                    provider=self.config.cache.provider,
                    config=self.config.cache.config,
                )
                self._providers["cache"] = cache_provider
                await cache_provider.connect()

            # Initialize sparse BM25 retriever when hybrid retrieval is configured.
            bm25_retriever = (
                BM25Retriever()
                if self.config.retrieval.mode == "hybrid"
                else None
            )

            # Create the observability manager.
            observability_manager = ObservabilityManager(
                config=self.config.observability,
                registry=self.registry,
            )

            # Track it before initialization so application cleanup
            # can manage it if initialization fails.
            self._providers["observability"] = observability_manager

            # Initialize configured observability providers.
            await observability_manager.initialize()

            self.observability_manager = observability_manager

            # Retrieve configured observability providers.
            logger = observability_manager.logger
            tracer = observability_manager.tracer
            metrics = observability_manager.metrics

            # Resolve SecurityManager (explicit or built from SecurityConfig).
            security_manager = self._resolve_security_manager()

            # Wire security audit logger when enabled and not already attached.
            if (
                self.config.security.audit_logging
                and isinstance(security_manager, SecurityManager)
                and hasattr(security_manager, "audit_logger")
                and security_manager.audit_logger is None
            ):
                security_manager.audit_logger = SecurityAuditLogger(logger=logger)

            query_guardrail = QueryGuardrail(
                strict_prompt_injection=self.config.retrieval.strict_prompt_injection,
                redact_pii=self.config.security.redact_query_pii,
                redact_secrets=self.config.security.redact_query_secrets,
            )

            # Create the main ORGANON engine.
            self.engine = OrganonEngine(
                security_manager=security_manager,
                vector_store=vector_store,
                embedding_provider=embedding_provider,
                metadata_store=metadata_store,
                registry=self.registry,
                ingestion_config=self.config.ingestion,
                retrieval_config=self.config.retrieval,
                pipeline_config=self.config.pipeline,
                tenant_configs=self.config.tenants,
                llm_provider=llm_provider,
                bm25_retriever=bm25_retriever,
                reranker=reranker,
                cache_provider=cache_provider,
                query_guardrail=query_guardrail,
                logger=logger,
                tracer=tracer,
                metrics=metrics,
            )

            # Mark application as initialized.
            self._initialized = True

        except Exception as exc:
            # Reset application component references.
            self.engine = None
            self.metadata_store = None
            self.observability_manager = None

            # Attempt cleanup of all created providers.
            cleanup_errors = await self._cleanup_providers()

            # Attach cleanup failures without hiding the original error.
            for error in cleanup_errors:
                exc.add_note(
                    f"Provider cleanup failed: {error!r}"
                )

            # Re-raise the original initialization error.
            raise

    async def close(self) -> None:
        """Close the ORGANON application and release resources."""

        # Avoid closing the application multiple times.
        if self._closed:
            return

        # Release application component references.
        self.engine = None
        self.metadata_store = None
        self.observability_manager = None

        # Attempt to clean up all initialized providers.
        cleanup_errors = await self._cleanup_providers()

        # Update lifecycle state even if cleanup fails.
        self._initialized = False
        self._closed = True

        # Report cleanup failures.
        if cleanup_errors:
            error = RuntimeError(
                "One or more providers failed to close."
            )

            for cleanup_error in cleanup_errors:
                error.add_note(
                    f"Provider cleanup failed: {cleanup_error!r}"
                )

            raise error

    async def health_check(self) -> dict[str, Any]:
        """Return lifecycle and component readiness status."""

        if self._closed:
            status = "closed"
        elif self._initialized and self.engine is not None:
            status = "healthy"
        else:
            status = "uninitialized"

        provider_states: dict[str, str] = {}
        for name, provider in self._providers.items():
            provider_states[name] = "ready" if provider is not None else "missing"

        return {
            "status": status,
            "initialized": self._initialized,
            "closed": self._closed,
            "providers": provider_states,
        }
