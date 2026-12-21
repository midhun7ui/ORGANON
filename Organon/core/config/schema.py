"""
ORGANON - Configuration Schema

Defines the structure of provider configurations.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProviderConfig:
    """Configuration for an individual provider."""

    provider: str
    config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate provider configuration."""

        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("Provider name must be a non-empty string.")

        if not isinstance(self.config, dict):
            raise ValueError("Provider config must be a dictionary.")


@dataclass
class ObservabilityProviderConfig:
    """Configuration for an observability provider."""

    enabled: bool = False
    provider: str | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate observability provider configuration."""

        if not isinstance(self.enabled, bool):
            raise ValueError("Provider enabled must be a boolean.")

        if self.enabled and (
            not isinstance(self.provider, str) or not self.provider.strip()
        ):
            raise ValueError("Enabled provider must have a valid provider name.")

        if self.provider is not None and not isinstance(self.provider, str):
            raise ValueError("Provider name must be a string or None.")

        if not isinstance(self.config, dict):
            raise ValueError("Provider config must be a dictionary.")


@dataclass
class ObservabilityConfig:
    """Configuration for ORGANON observability."""

    enabled: bool = False

    logging: ObservabilityProviderConfig = field(
        default_factory=lambda: ObservabilityProviderConfig(
            enabled=True,
            provider="standard",
        )
    )

    tracing: ObservabilityProviderConfig = field(
        default_factory=ObservabilityProviderConfig
    )

    metrics: ObservabilityProviderConfig = field(
        default_factory=ObservabilityProviderConfig
    )

    def validate(self) -> None:
        """Validate observability configuration."""

        if not isinstance(self.enabled, bool):
            raise ValueError("Observability enabled must be a boolean.")

        self.logging.validate()
        self.tracing.validate()
        self.metrics.validate()


@dataclass
class IngestionConfig:
    """Configuration for ORGANON's document ingestion pipeline."""

    default_loader: str | None = None
    chunker: ProviderConfig = field(
        default_factory=lambda: ProviderConfig(
            provider="recursive",
            config={"chunk_size": 1000, "overlap": 100},
        )
    )
    preprocessors: list[str] = field(
        default_factory=lambda: [
            "security_scanner",
            "pii_redaction",
            "text_normalizer",
        ]
    )
    max_concurrency: int = 4
    embedding_batch_size: int = 64
    max_embedding_concurrency: int = 2
    upsert_batch_size: int = 100

    def validate(self) -> None:
        """Validate ingestion configuration."""

        if self.default_loader is not None:
            if not isinstance(self.default_loader, str) or not self.default_loader.strip():
                raise ValueError("Ingestion default_loader must be a non-empty string or None.")

        if not isinstance(self.chunker, ProviderConfig):
            raise ValueError("Invalid ingestion chunker configuration.")
        self.chunker.validate()

        if not isinstance(self.preprocessors, list) or not all(
            isinstance(name, str) and name.strip() for name in self.preprocessors
        ):
            raise ValueError("Ingestion preprocessors must be a list of non-empty strings.")

        for field_name in (
            "max_concurrency",
            "embedding_batch_size",
            "max_embedding_concurrency",
            "upsert_batch_size",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Ingestion {field_name} must be a positive integer.")


@dataclass
class RetrievalConfig:
    """Configuration for ORGANON's retrieval and context pipeline."""

    mode: str = "dense"
    default_top_k: int = 5
    oversample_factor: int = 2
    reranker: ProviderConfig | None = None
    rerank_depth: int | None = None
    reranker_top_n: int | None = None
    deduplicate_before_rerank: bool = True
    retrieval_timeout_seconds: float | None = None
    min_relevance_score: float = 0.0
    max_context_chars: int = 8000
    enforce_version_check: bool = True
    strict_prompt_injection: bool = False
    semantic_cache_enabled: bool = False
    semantic_cache_threshold: float = 0.92
    semantic_cache_ttl_seconds: int = 300
    semantic_cache_max_entries: int = 50
    insufficient_context_message: str = (
        "I do not have enough verified context to answer this question."
    )

    def validate(self) -> None:
        """Validate retrieval configuration."""

        if self.mode not in {"dense", "hybrid"}:
            raise ValueError("Retrieval mode must be 'dense' or 'hybrid'.")

        if (
            isinstance(self.default_top_k, bool)
            or not isinstance(self.default_top_k, int)
            or self.default_top_k <= 0
        ):
            raise ValueError("Retrieval default_top_k must be a positive integer.")

        if (
            isinstance(self.oversample_factor, bool)
            or not isinstance(self.oversample_factor, int)
            or self.oversample_factor <= 0
        ):
            raise ValueError("Retrieval oversample_factor must be a positive integer.")

        if self.reranker is not None:
            if not isinstance(self.reranker, ProviderConfig):
                raise ValueError("Invalid retrieval reranker configuration.")
            self.reranker.validate()

        for opt_int in ("rerank_depth", "reranker_top_n"):
            val = getattr(self, opt_int)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0):
                raise ValueError(f"Retrieval {opt_int} must be a positive integer or None.")

        if not isinstance(self.deduplicate_before_rerank, bool):
            raise ValueError("Retrieval deduplicate_before_rerank must be a boolean.")

        if self.retrieval_timeout_seconds is not None and (
            isinstance(self.retrieval_timeout_seconds, bool)
            or not isinstance(self.retrieval_timeout_seconds, (int, float))
            or float(self.retrieval_timeout_seconds) <= 0
        ):
            raise ValueError("Retrieval retrieval_timeout_seconds must be a positive number or None.")

        if isinstance(self.min_relevance_score, bool) or not isinstance(
            self.min_relevance_score, (int, float)
        ):
            raise ValueError("Retrieval min_relevance_score must be a number.")

        if (
            isinstance(self.max_context_chars, bool)
            or not isinstance(self.max_context_chars, int)
            or self.max_context_chars <= 0
        ):
            raise ValueError("Retrieval max_context_chars must be a positive integer.")

        if not isinstance(self.enforce_version_check, bool):
            raise ValueError("Retrieval enforce_version_check must be a boolean.")

        if not isinstance(self.strict_prompt_injection, bool):
            raise ValueError("Retrieval strict_prompt_injection must be a boolean.")

        if not isinstance(self.semantic_cache_enabled, bool):
            raise ValueError("Retrieval semantic_cache_enabled must be a boolean.")

        if (
            isinstance(self.semantic_cache_threshold, bool)
            or not isinstance(self.semantic_cache_threshold, (int, float))
            or not 0.0 < float(self.semantic_cache_threshold) <= 1.0
        ):
            raise ValueError("Retrieval semantic_cache_threshold must be in (0.0, 1.0].")

        for cache_int in ("semantic_cache_ttl_seconds", "semantic_cache_max_entries"):
            val = getattr(self, cache_int)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Retrieval {cache_int} must be a positive integer.")

        if (
            not isinstance(self.insufficient_context_message, str)
            or not self.insufficient_context_message.strip()
        ):
            raise ValueError(
                "Retrieval insufficient_context_message must be a non-empty string."
            )


@dataclass
class SecurityConfig:
    """Cross-cutting security configuration for ORGANON."""

    require_tls: bool = False
    redact_query_pii: bool = True
    redact_query_secrets: bool = True
    audit_logging: bool = True
    authentication: ProviderConfig | None = None
    authorization: ProviderConfig | None = None
    resource_authorization: ProviderConfig | None = None

    def validate(self) -> None:
        """Validate security configuration."""

        for field_name in (
            "require_tls",
            "redact_query_pii",
            "redact_query_secrets",
            "audit_logging",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"Security {field_name} must be a boolean.")

        for provider_field in (
            "authentication",
            "authorization",
            "resource_authorization",
        ):
            val = getattr(self, provider_field)
            if val is not None:
                if not isinstance(val, ProviderConfig):
                    raise ValueError(f"Invalid security {provider_field} configuration.")
                val.validate()


@dataclass
class PipelineConfig:
    """Customizable pipeline execution defaults."""

    default_system_prompt: str | None = None
    default_temperature: float = 0.2
    default_max_tokens: int | None = None
    evaluate_responses: bool = False

    def validate(self) -> None:
        """Validate pipeline configuration."""

        if self.default_system_prompt is not None and (
            not isinstance(self.default_system_prompt, str)
            or not self.default_system_prompt.strip()
        ):
            raise ValueError("Pipeline default_system_prompt must be a non-empty string or None.")

        if isinstance(self.default_temperature, bool) or not isinstance(
            self.default_temperature, (int, float)
        ):
            raise ValueError("Pipeline default_temperature must be a number.")
        if not 0.0 <= float(self.default_temperature) <= 2.0:
            raise ValueError("Pipeline default_temperature must be between 0.0 and 2.0.")

        if self.default_max_tokens is not None and (
            isinstance(self.default_max_tokens, bool)
            or not isinstance(self.default_max_tokens, int)
            or self.default_max_tokens <= 0
        ):
            raise ValueError("Pipeline default_max_tokens must be a positive integer or None.")

        if not isinstance(self.evaluate_responses, bool):
            raise ValueError("Pipeline evaluate_responses must be a boolean.")


@dataclass
class TenantConfig:
    """Tenant-specific overrides for ingestion, retrieval, and generation."""

    default_top_k: int | None = None
    min_relevance_score: float | None = None
    rerank_depth: int | None = None
    reranker_top_n: int | None = None
    system_prompt: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    chunker: ProviderConfig | None = None
    preprocessors: list[str] | None = None

    def validate(self) -> None:
        """Validate tenant-specific configuration overrides."""

        for int_field in ("default_top_k", "rerank_depth", "reranker_top_n", "max_tokens"):
            val = getattr(self, int_field)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0):
                raise ValueError(f"Tenant {int_field} must be a positive integer or None.")

        if self.min_relevance_score is not None and (
            isinstance(self.min_relevance_score, bool)
            or not isinstance(self.min_relevance_score, (int, float))
        ):
            raise ValueError("Tenant min_relevance_score must be a number or None.")

        if self.system_prompt is not None and (
            not isinstance(self.system_prompt, str) or not self.system_prompt.strip()
        ):
            raise ValueError("Tenant system_prompt must be a non-empty string or None.")

        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
                raise ValueError("Tenant temperature must be a number or None.")
            if not 0.0 <= float(self.temperature) <= 2.0:
                raise ValueError("Tenant temperature must be between 0.0 and 2.0.")

        if self.chunker is not None:
            if not isinstance(self.chunker, ProviderConfig):
                raise ValueError("Invalid tenant chunker configuration.")
            self.chunker.validate()

        if self.preprocessors is not None:
            if not isinstance(self.preprocessors, list) or not all(
                isinstance(name, str) and name.strip() for name in self.preprocessors
            ):
                raise ValueError("Tenant preprocessors must be a list of non-empty strings.")


@dataclass
class OrganonConfig:
    """Main configuration for the ORGANON application."""

    metadata_store: ProviderConfig
    vector_store: ProviderConfig
    embedding: ProviderConfig

    observability: ObservabilityConfig = field(
        default_factory=ObservabilityConfig
    )
    ingestion: IngestionConfig = field(
        default_factory=IngestionConfig
    )
    retrieval: RetrievalConfig = field(
        default_factory=RetrievalConfig
    )
    security: SecurityConfig = field(
        default_factory=SecurityConfig
    )
    pipeline: PipelineConfig = field(
        default_factory=PipelineConfig
    )
    tenants: dict[str, TenantConfig] = field(
        default_factory=dict
    )
    llm: ProviderConfig | None = None
    cache: ProviderConfig | None = None

    def get_tenant_config(self, tenant_id: str) -> TenantConfig | None:
        """Return tenant-specific configuration overrides if defined."""

        return self.tenants.get(tenant_id)

    def _validate_tls_endpoints(self) -> None:
        if not self.security.require_tls:
            return

        for provider_cfg in (
            self.vector_store,
            self.embedding,
            self.llm,
            self.cache,
        ):
            if provider_cfg is None:
                continue
            for key in ("url", "base_url", "index_host"):
                endpoint = provider_cfg.config.get(key)
                if isinstance(endpoint, str) and endpoint.strip():
                    lower = endpoint.strip().lower()
                    if lower.startswith(("http://", "redis://")):
                        raise ValueError(
                            f"TLS is required for '{provider_cfg.provider}.{key}' when security.require_tls is enabled."
                        )

        db_url = self.metadata_store.config.get("database_url")
        if isinstance(db_url, str) and db_url.strip():
            lower_db = db_url.lower()
            if "ssl=" not in lower_db and "sslmode=" not in lower_db:
                raise ValueError(
                    "TLS (ssl=require or sslmode=require) is required in metadata_store.database_url when security.require_tls is enabled."
                )

    def validate(self) -> None:
        """Validate the complete ORGANON configuration."""

        if not isinstance(self.metadata_store, ProviderConfig):
            raise ValueError("Invalid metadata store configuration.")

        if not isinstance(self.vector_store, ProviderConfig):
            raise ValueError("Invalid vector store configuration.")

        if not isinstance(self.embedding, ProviderConfig):
            raise ValueError("Invalid embedding configuration.")

        if not isinstance(self.observability, ObservabilityConfig):
            raise ValueError("Invalid observability configuration.")

        if not isinstance(self.ingestion, IngestionConfig):
            raise ValueError("Invalid ingestion configuration.")

        if not isinstance(self.retrieval, RetrievalConfig):
            raise ValueError("Invalid retrieval configuration.")

        if not isinstance(self.security, SecurityConfig):
            raise ValueError("Invalid security configuration.")

        if not isinstance(self.pipeline, PipelineConfig):
            raise ValueError("Invalid pipeline configuration.")

        if not isinstance(self.tenants, dict):
            raise ValueError("Tenants configuration must be a dictionary.")

        for tenant_id, tenant_cfg in self.tenants.items():
            if not isinstance(tenant_id, str) or not tenant_id.strip():
                raise ValueError("Tenant config keys must be non-empty strings.")
            if not isinstance(tenant_cfg, TenantConfig):
                raise ValueError(f"Invalid tenant configuration for '{tenant_id}'.")
            tenant_cfg.validate()

        if self.llm is not None and not isinstance(self.llm, ProviderConfig):
            raise ValueError("Invalid LLM configuration.")

        if self.cache is not None and not isinstance(self.cache, ProviderConfig):
            raise ValueError("Invalid cache configuration.")

        self.metadata_store.validate()
        self.vector_store.validate()
        self.embedding.validate()
        self.observability.validate()
        self.ingestion.validate()
        self.retrieval.validate()
        self.security.validate()
        self.pipeline.validate()
        if self.llm is not None:
            self.llm.validate()
        if self.cache is not None:
            self.cache.validate()
        self._validate_tls_endpoints()