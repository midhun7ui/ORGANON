"""
ORGANON - Configuration Loader

Loads configuration data from external sources.
"""

import os
import re

from pathlib import Path
from typing import Any

import yaml
from core.exceptions import ConfigurationError
from core.config.schema import (
    OrganonConfig,
    ProviderConfig,
    IngestionConfig,
    RetrievalConfig,
    SecurityConfig,
    PipelineConfig,
    TenantConfig,
    ObservabilityConfig,
    ObservabilityProviderConfig,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load configuration data from a YAML file."""

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML configuration file: {path}") from exc

    except OSError as exc:
        raise ConfigurationError(f"Unable to read configuration file: {path}") from exc

    # Ensure the YAML root is a dictionary.
    if not isinstance(data, dict):
        raise ConfigurationError("Configuration file must contain a YAML mapping.")

    return data


def parse_observability_provider(
    data: Any,
    *,
    default_enabled: bool = False,
    default_provider: str | None = None,
) -> ObservabilityProviderConfig:
    """Parse an individual observability provider configuration."""

    if not isinstance(data, dict):
        raise ValueError("Observability provider configuration must be a dictionary.")

    provider_config = ObservabilityProviderConfig(
        enabled=default_enabled,
        provider=default_provider,
    )

    if "enabled" in data:
        provider_config.enabled = data["enabled"]

    if "provider" in data:
        provider_config.provider = data["provider"]

    if "config" in data:
        provider_config.config = data["config"]

    provider_config.validate()

    return provider_config


def parse_ingestion_config(data: Any) -> IngestionConfig:
    """Parse optional ingestion pipeline configuration."""

    if not isinstance(data, dict):
        raise ValueError("Ingestion configuration must be a dictionary.")

    ingestion = IngestionConfig()

    if "default_loader" in data:
        ingestion.default_loader = data["default_loader"]

    if "chunker" in data:
        chunker_data = data["chunker"]
        if not isinstance(chunker_data, dict):
            raise ValueError("Ingestion chunker configuration must be a dictionary.")
        ingestion.chunker = ProviderConfig(**chunker_data)

    if "preprocessors" in data:
        ingestion.preprocessors = data["preprocessors"]

    if "max_concurrency" in data:
        ingestion.max_concurrency = data["max_concurrency"]

    if "embedding_batch_size" in data:
        ingestion.embedding_batch_size = data["embedding_batch_size"]

    if "max_embedding_concurrency" in data:
        ingestion.max_embedding_concurrency = data["max_embedding_concurrency"]

    if "upsert_batch_size" in data:
        ingestion.upsert_batch_size = data["upsert_batch_size"]

    ingestion.validate()
    return ingestion


def parse_retrieval_config(data: Any) -> RetrievalConfig:
    """Parse optional retrieval and context pipeline configuration."""

    if not isinstance(data, dict):
        raise ValueError("Retrieval configuration must be a dictionary.")

    retrieval = RetrievalConfig()

    if "mode" in data:
        retrieval.mode = data["mode"]
    if "default_top_k" in data:
        retrieval.default_top_k = data["default_top_k"]
    if "oversample_factor" in data:
        retrieval.oversample_factor = data["oversample_factor"]
    if "reranker" in data and data["reranker"] is not None:
        if not isinstance(data["reranker"], dict):
            raise ValueError("Retrieval reranker configuration must be a dictionary.")
        retrieval.reranker = ProviderConfig(**data["reranker"])
    if "rerank_depth" in data:
        retrieval.rerank_depth = data["rerank_depth"]
    if "reranker_top_n" in data:
        retrieval.reranker_top_n = data["reranker_top_n"]
    if "deduplicate_before_rerank" in data:
        retrieval.deduplicate_before_rerank = data["deduplicate_before_rerank"]
    if "retrieval_timeout_seconds" in data:
        retrieval.retrieval_timeout_seconds = data["retrieval_timeout_seconds"]
    if "min_relevance_score" in data:
        retrieval.min_relevance_score = data["min_relevance_score"]
    if "max_context_chars" in data:
        retrieval.max_context_chars = data["max_context_chars"]
    if "enforce_version_check" in data:
        retrieval.enforce_version_check = data["enforce_version_check"]
    if "strict_prompt_injection" in data:
        retrieval.strict_prompt_injection = data["strict_prompt_injection"]
    if "semantic_cache_enabled" in data:
        retrieval.semantic_cache_enabled = data["semantic_cache_enabled"]
    if "semantic_cache_threshold" in data:
        retrieval.semantic_cache_threshold = data["semantic_cache_threshold"]
    if "semantic_cache_ttl_seconds" in data:
        retrieval.semantic_cache_ttl_seconds = data["semantic_cache_ttl_seconds"]
    if "semantic_cache_max_entries" in data:
        retrieval.semantic_cache_max_entries = data["semantic_cache_max_entries"]
    if "insufficient_context_message" in data:
        retrieval.insufficient_context_message = data["insufficient_context_message"]

    retrieval.validate()
    return retrieval


def parse_security_config(data: Any) -> SecurityConfig:
    """Parse optional cross-cutting security configuration."""

    if not isinstance(data, dict):
        raise ValueError("Security configuration must be a dictionary.")

    security = SecurityConfig()

    if "require_tls" in data:
        security.require_tls = data["require_tls"]
    if "redact_query_pii" in data:
        security.redact_query_pii = data["redact_query_pii"]
    if "redact_query_secrets" in data:
        security.redact_query_secrets = data["redact_query_secrets"]
    if "audit_logging" in data:
        security.audit_logging = data["audit_logging"]
    for provider_field in ("authentication", "authorization", "resource_authorization"):
        if provider_field in data and data[provider_field] is not None:
            if not isinstance(data[provider_field], dict):
                raise ValueError(f"Security {provider_field} configuration must be a dictionary.")
            setattr(security, provider_field, ProviderConfig(**data[provider_field]))

    security.validate()
    return security


def parse_pipeline_config(data: Any) -> PipelineConfig:
    """Parse optional pipeline customization configuration."""

    if not isinstance(data, dict):
        raise ValueError("Pipeline configuration must be a dictionary.")

    pipeline = PipelineConfig()

    if "default_system_prompt" in data:
        pipeline.default_system_prompt = data["default_system_prompt"]
    if "default_temperature" in data:
        pipeline.default_temperature = data["default_temperature"]
    if "default_max_tokens" in data:
        pipeline.default_max_tokens = data["default_max_tokens"]
    if "evaluate_responses" in data:
        pipeline.evaluate_responses = data["evaluate_responses"]

    pipeline.validate()
    return pipeline


def parse_tenants_config(data: Any) -> dict[str, TenantConfig]:
    """Parse optional per-tenant override configurations."""

    if not isinstance(data, dict):
        raise ValueError("Tenants configuration must be a dictionary.")

    tenants: dict[str, TenantConfig] = {}
    for tenant_id, raw_cfg in data.items():
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"Configuration for tenant '{tenant_id}' must be a dictionary.")

        tenant_cfg = TenantConfig()
        for field_name in (
            "default_top_k",
            "min_relevance_score",
            "rerank_depth",
            "reranker_top_n",
            "system_prompt",
            "temperature",
            "max_tokens",
            "preprocessors",
        ):
            if field_name in raw_cfg:
                setattr(tenant_cfg, field_name, raw_cfg[field_name])

        if "chunker" in raw_cfg and raw_cfg["chunker"] is not None:
            if not isinstance(raw_cfg["chunker"], dict):
                raise ValueError(f"Chunker configuration for tenant '{tenant_id}' must be a dictionary.")
            tenant_cfg.chunker = ProviderConfig(**raw_cfg["chunker"])

        tenant_cfg.validate()
        tenants[tenant_id] = tenant_cfg

    return tenants


def parse_config(data: dict[str, Any]) -> OrganonConfig:
    """Convert configuration data into an OrganonConfig object."""

    if not isinstance(data, dict):
        raise ConfigurationError("Configuration data must be a dictionary.")

    try:
        # Extract provider configurations.
        metadata_store_data = data["metadata_store"]
        vector_store_data = data["vector_store"]
        embedding_data = data["embedding"]

        # Create provider configuration objects.
        metadata_store = ProviderConfig(**metadata_store_data)
        vector_store = ProviderConfig(**vector_store_data)
        embedding = ProviderConfig(**embedding_data)

        # Extract observability configuration.
        observability_data = data.get("observability", {})

        if not isinstance(observability_data, dict):
            raise ValueError("Observability configuration must be a dictionary.")

        # Create observability configuration.
        observability = ObservabilityConfig(
            enabled=observability_data.get("enabled", False),
            logging=parse_observability_provider(
                observability_data.get("logging", {}),
                default_enabled=True,
                default_provider="standard",
            ),
            tracing=parse_observability_provider(
                observability_data.get("tracing", {}),
            ),
            metrics=parse_observability_provider(
                observability_data.get("metrics", {}),
            ),
        )

        # Extract optional ingestion configuration.
        ingestion_data = data.get("ingestion", {})
        ingestion = parse_ingestion_config(ingestion_data)

        # Extract optional retrieval, security, pipeline, and tenant configurations.
        retrieval_data = data.get("retrieval", {})
        retrieval = parse_retrieval_config(retrieval_data)
        security = parse_security_config(data.get("security", {}))
        pipeline = parse_pipeline_config(data.get("pipeline", {}))
        tenants = parse_tenants_config(data.get("tenants", {}))

        # Extract optional LLM configuration.
        llm = None
        if "llm" in data and data["llm"] is not None:
            llm_data = data["llm"]
            if not isinstance(llm_data, dict):
                raise ValueError("LLM configuration must be a dictionary.")
            llm = ProviderConfig(**llm_data)

        # Extract optional cache configuration.
        cache = None
        if "cache" in data and data["cache"] is not None:
            cache_data = data["cache"]
            if not isinstance(cache_data, dict):
                raise ValueError("Cache configuration must be a dictionary.")
            cache = ProviderConfig(**cache_data)

        # Create the main application configuration.
        config = OrganonConfig(
            metadata_store=metadata_store,
            vector_store=vector_store,
            embedding=embedding,
            observability=observability,
            ingestion=ingestion,
            retrieval=retrieval,
            security=security,
            pipeline=pipeline,
            tenants=tenants,
            llm=llm,
            cache=cache,
        )

        # Validate the complete configuration.
        config.validate()

        return config

    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid ORGANON configuration: {exc}") from exc


def resolve_environment_variables(data: Any) -> Any:
    """Resolve environment variable references in configuration data."""

    if isinstance(data, dict):
        return {
            (
                resolve_environment_variables(key)
                if isinstance(key, str)
                else key
            ): resolve_environment_variables(value)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [resolve_environment_variables(item) for item in data]

    if isinstance(data, str):
        pattern = r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}"

        def replace(match: re.Match) -> str:
            variable = match.group(1)
            default_value = match.group(2)
            value = os.environ.get(variable)

            if value is None:
                if default_value is not None:
                    return default_value
                raise ConfigurationError(
                    f"Environment variable '{variable}' is not set."
                )

            return value

        return re.sub(pattern, replace, data)

    return data


def load_config(path: str | Path) -> OrganonConfig:
    """Load and validate ORGANON configuration from a YAML file."""

    data = load_yaml(path)
    data = resolve_environment_variables(data)

    return parse_config(data)
