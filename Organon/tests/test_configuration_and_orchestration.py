from unittest.mock import AsyncMock, MagicMock

import pytest

from core.application import Organon
from core.config.loader import load_config, parse_config
from core.config.schema import PipelineConfig, TenantConfig
from core.documents.models import DocumentRecord, DocumentVersion, VersionStatus
from core.engine.engine import OrganonEngine
from core.engine.orchestrator import PipelineOrchestrator
from core.exceptions import ConfigurationError
from core.generation.base import GenerationResponse, TokenUsage
from core.ingestion.models import IngestionItem
from core.security.base import AuthenticationProvider, UserContext
from core.security.manager import SecurityManager
from core.security.rbac import Permission, Role, RoleBasedAuthorization
from core.vectorstores.base import VectorSearchResult


class _TenantAuth(AuthenticationProvider):
    async def authenticate(self, credentials):
        tenant = credentials.get("tenant", "tenant-a")
        return UserContext(user_id=f"user-{tenant}", tenant_id=tenant, roles={"user"})


def _make_sec():
    return SecurityManager(
        authentication=_TenantAuth(),
        authorization=RoleBasedAuthorization(
            {
                "user": Role(
                    "user",
                    frozenset({Permission("document:read"), Permission("document:write")}),
                )
            }
        ),
    )


def test_env_var_default_syntax_and_full_config_parsing(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_DB_URL", "postgresql+asyncpg://u:p@localhost/organon")
    monkeypatch.delenv("TEST_CHROMA_HOST", raising=False)

    yaml_file = tmp_path / "organon.yaml"
    yaml_file.write_text(
        """
metadata_store:
  provider: postgresql
  config:
    database_url: ${TEST_DB_URL}
vector_store:
  provider: chroma
  config:
    host: ${TEST_CHROMA_HOST:-127.0.0.1}
    port: 8000
embedding:
  provider: sentence_transformers
  config: {}
pipeline:
  default_system_prompt: Global system instructions.
  default_temperature: 0.1
  default_max_tokens: 300
  evaluate_responses: true
tenants:
  acme:
    default_top_k: 8
    min_relevance_score: 0.6
    rerank_depth: 12
    system_prompt: Acme specific prompt.
    temperature: 0.0
    chunker:
      provider: structure_aware
      config:
        chunk_size: 600
        overlap: 60
    preprocessors:
      - security_scanner
      - text_normalizer
""",
        encoding="utf-8",
    )

    cfg = load_config(yaml_file)
    assert cfg.vector_store.config["host"] == "127.0.0.1"
    assert cfg.pipeline.evaluate_responses is True
    assert cfg.pipeline.default_max_tokens == 300
    assert cfg.get_tenant_config("acme").default_top_k == 8
    assert cfg.get_tenant_config("acme").chunker.provider == "structure_aware"
    assert cfg.get_tenant_config("missing") is None

    # Strict variable without default still fails.
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("metadata_store:\n  provider: postgresql\n  config:\n    database_url: ${MISSING_VAR}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="MISSING_VAR"):
        load_config(bad_yaml)


@pytest.mark.asyncio
async def test_organon_from_yaml_async_context_security_auto_build_and_health_check(
    tmp_path, monkeypatch
):
    metadata_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    vector_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    embedding_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedding_provider)

    yaml_file = tmp_path / "app.yaml"
    yaml_file.write_text(
        """
metadata_store:
  provider: postgresql
  config:
    database_url: postgresql+asyncpg://u:p@localhost/db
vector_store:
  provider: chroma
  config: {}
embedding:
  provider: sentence_transformers
  config: {}
security:
  authentication:
    provider: api_key
    config:
      keys:
        secret-1:
          user_id: alice
          tenant_id: acme
          permissions: ["document:read"]
  authorization:
    provider: permissions
    config: {}
""",
        encoding="utf-8",
    )

    app = Organon.from_yaml(yaml_file)
    pre_health = await app.health_check()
    assert pre_health["status"] == "uninitialized"

    async with app as initialized_app:
        health = await initialized_app.health_check()
        assert health["status"] == "healthy"
        assert health["initialized"] is True
        assert "metadata_store" in health["providers"]
        sec_ctx = await initialized_app.security_manager.authorize(
            {"api_key": "secret-1"},
            "document:read",
        )
        assert sec_ctx.user_id == "alice"
        assert sec_ctx.tenant_id == "acme"

    post_health = await app.health_check()
    assert post_health["status"] == "closed"


@pytest.mark.asyncio
async def test_tenant_specific_runtime_overrides_in_engine():
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="doc-1",
            document="Tenant specific knowledge content.",
            score=0.55,
            metadata={"document_id": "doc-1"},
        )
    ]
    embedder = AsyncMock()
    embedder.embed_query.return_value = [0.1, 0.2]

    llm = AsyncMock()
    llm.generate.return_value = GenerationResponse(
        content="Tenant grounded answer [1].",
        model="gpt-4o-mini",
        usage=TokenUsage(10, 5, 15),
    )

    engine = OrganonEngine(
        security_manager=_make_sec(),
        vector_store=vector_store,
        embedding_provider=embedder,
        pipeline_config=PipelineConfig(
            default_system_prompt="Global prompt",
            default_temperature=0.5,
        ),
        tenant_configs={
            "strict-tenant": TenantConfig(
                default_top_k=2,
                min_relevance_score=0.8,
                system_prompt="Strict prompt",
                temperature=0.0,
            ),
            "lenient-tenant": TenantConfig(
                default_top_k=3,
                min_relevance_score=0.3,
                system_prompt="Lenient prompt",
                temperature=0.1,
                max_tokens=150,
            ),
        },
        llm_provider=llm,
    )

    # strict-tenant requires score >= 0.8 -> 0.55 is insufficient, LLM skipped.
    strict_res = await engine.query({"tenant": "strict-tenant"}, "Question?")
    assert strict_res.sufficient_context is False
    llm.generate.assert_not_awaited()

    # lenient-tenant accepts score >= 0.3 and receives tenant system_prompt/temperature/max_tokens.
    lenient_res = await engine.query({"tenant": "lenient-tenant"}, "Question?")
    assert lenient_res.sufficient_context is True
    sent_req = llm.generate.await_args.args[0]
    assert sent_req.system_prompt == "Lenient prompt"
    assert sent_req.temperature == 0.1
    assert sent_req.max_tokens == 150


@pytest.mark.asyncio
async def test_pipeline_orchestrator_end_to_end_ingest_and_ask(tmp_path, monkeypatch):
    doc_file = tmp_path / "notes.txt"
    doc_file.write_text("ORGANON orchestrates ingestion, retrieval, generation, and evaluation.", encoding="utf-8")

    metadata_store = AsyncMock()
    metadata_store.connect = AsyncMock()
    metadata_store.close = AsyncMock()
    metadata_store.get_document.side_effect = [
        None,
        DocumentRecord(id="doc-1", tenant_id="tenant-a", current_version_id="ver-1"),
    ]
    metadata_store.create_document.side_effect = lambda r: r
    metadata_store.create_version.return_value = DocumentVersion(id="ver-1", document_id="doc-1", version_number=1)
    metadata_store.activate_version.return_value = DocumentVersion(
        id="ver-1", document_id="doc-1", version_number=1, status=VersionStatus.ACTIVE
    )

    vector_store = AsyncMock()
    vector_store.connect = AsyncMock()
    vector_store.close = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="ver-1:0",
            document="ORGANON orchestrates ingestion, retrieval, generation, and evaluation.",
            score=0.92,
            metadata={"document_id": "doc-1", "version_id": "ver-1"},
        )
    ]

    embedder = AsyncMock()
    embedder.connect = AsyncMock()
    embedder.close = AsyncMock()
    embedder.embed_documents.return_value = [[0.1, 0.9]]
    embedder.embed_query.return_value = [0.1, 0.9]

    llm = AsyncMock()
    llm.connect = AsyncMock()
    llm.close = AsyncMock()
    llm.generate.return_value = GenerationResponse(
        content="ORGANON orchestrates ingestion, retrieval, generation, and evaluation [1].",
        model="gpt-4o-mini",
        usage=TokenUsage(30, 12, 42),
    )

    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedder)
    monkeypatch.setattr("core.application.create_llm_provider", lambda **kw: llm)

    config = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "llm": {"provider": "openai", "config": {"model": "gpt-4o-mini", "api_key": "k"}},
            "pipeline": {"evaluate_responses": True},
        }
    )

    sec = SecurityManager(
        authentication=_TenantAuth(),
        authorization=RoleBasedAuthorization(
            {"user": Role("user", frozenset({Permission("document:read"), Permission("document:write")}))}
        ),
        resource_authorization=MagicMock(authorize=AsyncMock(return_value=True)),
    )

    async with PipelineOrchestrator(Organon(config=config, security_manager=sec)) as orchestrator:
        health = await orchestrator.health_check()
        assert health["status"] == "healthy"

        outcome = await orchestrator.ingest_and_ask(
            credentials={"tenant": "tenant-a"},
            items=[IngestionItem(source=doc_file, document_id="doc-1")],
            query="What does ORGANON orchestrate?",
        )

        assert len(outcome.ingestion_results) == 1
        assert outcome.ingestion_results[0].status == "active"
        assert outcome.query_result.sufficient_context is True
        assert outcome.evaluation_report is not None
        assert outcome.evaluation_report.passed is True
