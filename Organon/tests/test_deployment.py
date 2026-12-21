import pytest
import tomllib
from pathlib import Path

import yaml

from core.config.loader import load_config, resolve_environment_variables
from core.exceptions import ConfigurationError
from core.security.base import UserContext
from core.security.resource_acl import (
    ResourceContext,
    TenantScopedResourceACLProvider,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_environment_variables_resolves_dict_keys(monkeypatch):
    monkeypatch.setenv("ORGANON_TEST_KEY", "secret-key-123")
    resolved = resolve_environment_variables(
        {
            "keys": {
                "${ORGANON_TEST_KEY}": {
                    "user_id": "u1",
                    "tenant_id": "${ORGANON_TEST_TENANT:-default}",
                }
            }
        }
    )

    assert "secret-key-123" in resolved["keys"]
    assert resolved["keys"]["secret-key-123"]["tenant_id"] == "default"


def test_config_local_yaml_loads_and_validates(monkeypatch):
    monkeypatch.setenv(
        "ORGANON_DATABASE_URL",
        "postgresql+asyncpg://organon:testpass@postgres:5432/organon",
    )
    monkeypatch.setenv("ORGANON_CHROMA_HOST", "chroma")
    monkeypatch.setenv("ORGANON_API_KEY", "ci-local-key")

    config = load_config(PROJECT_ROOT / "config.local.yaml")

    assert config.metadata_store.provider == "postgresql"
    assert (
        config.metadata_store.config["database_url"]
        == "postgresql+asyncpg://organon:testpass@postgres:5432/organon"
    )
    assert config.vector_store.provider == "chroma"
    assert config.vector_store.config["host"] == "chroma"
    assert config.vector_store.config["port"] == 8000
    assert config.embedding.provider == "sentence_transformers"
    assert config.llm is not None
    assert config.llm.provider == "openai_compatible"
    assert config.cache is not None
    assert config.cache.provider == "in_memory"
    assert config.retrieval.reranker is not None
    assert config.retrieval.reranker.provider == "lexical"
    assert config.security.authentication is not None
    assert "ci-local-key" in config.security.authentication.config["keys"]
    assert config.security.resource_authorization is not None
    assert config.security.resource_authorization.provider == "tenant_acl"
    assert config.ingestion.preprocessors == [
        "security_scanner",
        "pii_redaction",
        "text_normalizer",
    ]


@pytest.mark.asyncio
async def test_tenant_scoped_resource_acl_provider_enforces_tenant_and_actions():
    acl = TenantScopedResourceACLProvider(
        rules=[
            {
                "tenant_id": "*",
                "resource_type": "document",
                "resource_id": "*",
                "principal_type": "role",
                "principal_id": "admin",
                "actions": ["document:read", "document:write"],
            }
        ]
    )

    admin = UserContext(user_id="u1", tenant_id="tenant-a", roles={"admin"})
    reader = UserContext(user_id="u2", tenant_id="tenant-a", roles={"viewer"})

    same_tenant_doc = ResourceContext(
        resource_id="doc-1", resource_type="document", tenant_id="tenant-a"
    )
    cross_tenant_doc = ResourceContext(
        resource_id="doc-1", resource_type="document", tenant_id="tenant-b"
    )

    assert await acl.authorize(admin, same_tenant_doc, "document:write") is True
    assert await acl.authorize(admin, cross_tenant_doc, "document:read") is False
    assert await acl.authorize(reader, same_tenant_doc, "document:read") is False
    assert await acl.authorize(admin, same_tenant_doc, "document:delete") is False


def test_tenant_scoped_resource_acl_provider_rejects_invalid_rules():
    with pytest.raises(ConfigurationError):
        TenantScopedResourceACLProvider(rules=[{"tenant_id": "default"}])

    with pytest.raises(ConfigurationError):
        TenantScopedResourceACLProvider(rules="invalid")  # type: ignore[arg-type]


def test_config_example_yaml_loads_and_validates(monkeypatch):
    monkeypatch.setenv(
        "ORGANON_DATABASE_URL",
        "postgresql+asyncpg://organon:testpass@localhost:5432/organon",
    )
    monkeypatch.delenv("ORGANON_CHROMA_HOST", raising=False)

    config = load_config(PROJECT_ROOT / "config.example.yaml")

    assert config.vector_store.config["host"] == "localhost"
    assert config.vector_store.config["port"] == 8000


def test_deployment_manifests_are_valid_and_aligned():
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["name"] == "organon"
    assert pyproject["project"]["scripts"]["organon"] == "core.cli.main:main"

    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text("utf-8"))
    assert {"postgres", "chroma", "redis", "organon-api"} <= set(compose["services"])
    api_env = compose["services"]["organon-api"]["environment"]
    assert api_env["ORGANON_CHROMA_HOST"] == "chroma"
    assert api_env["ORGANON_RUN_MIGRATIONS"] == "true"

    infra_compose = yaml.safe_load(
        (PROJECT_ROOT / "Organon" / "docker-compose.yml").read_text("utf-8")
    )
    assert {"postgres", "chroma"} <= set(infra_compose["services"])

    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text("utf-8")
    assert "USER organon" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "EXPOSE 8080" in dockerfile

    entrypoint = PROJECT_ROOT / "scripts" / "docker-entrypoint.sh"
    assert entrypoint.is_file()
    assert "ORGANON_RUN_MIGRATIONS" in entrypoint.read_text("utf-8")
    assert (PROJECT_ROOT / ".env.example").is_file()
    assert (PROJECT_ROOT / ".dockerignore").is_file()
