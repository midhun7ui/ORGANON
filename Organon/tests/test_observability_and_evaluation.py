import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from core.application import Organon
from core.config.loader import parse_config
from core.config.schema import ObservabilityConfig, ObservabilityProviderConfig
from core.engine.engine import OrganonEngine
from core.evaluation.evaluators import (
    CitationValidationEvaluator,
    EvaluationSuite,
    GroundednessEvaluator,
    RetrievalRelevanceEvaluator,
)
from core.evaluation.feedback import InMemoryFeedbackStore
from core.evaluation.models import EvaluationCase
from core.exceptions import AuthenticationError, ValidationError
from core.generation.base import GenerationResponse, TokenUsage
from core.observability.manager import ObservabilityManager
from core.observability.metrics.providers.register import register_metrics_providers
from core.observability.metrics.providers.standard import StandardMetricsProvider
from core.observability.telemetry import CostEstimator, SecurityAnomalyDetector
from core.observability.tracing.providers.arize_phoenix import ArizePhoenixTracer
from core.observability.tracing.providers.langfuse import LangfuseTracer
from core.observability.tracing.providers.opentelemetry import OpenTelemetryTracer
from core.observability.tracing.providers.register import register_tracing_providers
from core.registry import Registry
from core.security.base import AuthenticationProvider, UserContext
from core.security.manager import SecurityManager
from core.security.rbac import Permission, Role, RoleBasedAuthorization
from core.vectorstores.base import VectorSearchResult


class _Auth(AuthenticationProvider):
    async def authenticate(self, credentials):
        if credentials.get("token") == "bad":
            raise AuthenticationError("Denied")
        return UserContext("u1", "tenant-obs", roles={"reader"})


def _make_security():
    return SecurityManager(
        authentication=_Auth(),
        authorization=RoleBasedAuthorization(
            {"reader": Role("reader", frozenset({Permission("document:read")}))}
        ),
    )


@pytest.mark.asyncio
async def test_metrics_provider_and_observability_manager():
    registry = Registry()
    register_metrics_providers(registry)
    assert "standard" in registry.list_providers("metrics")

    config = ObservabilityConfig(
        enabled=True,
        logging=ObservabilityProviderConfig(enabled=False),
        tracing=ObservabilityProviderConfig(enabled=False),
        metrics=ObservabilityProviderConfig(enabled=True, provider="standard"),
    )
    manager = ObservabilityManager(config, registry)
    await manager.initialize()

    assert isinstance(manager.metrics, StandardMetricsProvider)
    manager.metrics.increment("requests", 2, tags={"tenant": "t1"})
    manager.metrics.record_histogram("latency_ms", 12.5)
    manager.metrics.set_gauge("active_workers", 4)

    snap = manager.metrics.snapshot()
    assert snap["counters"]["requests{'tenant': 't1'}"] == 2.0
    assert snap["gauges"]["active_workers"] == 4.0
    assert snap["histograms"]["latency_ms"]["avg"] == 12.5

    await manager.close()
    assert manager.metrics is None


def test_opentelemetry_tracer_exports_spans_and_records_errors():
    exporter = InMemorySpanExporter()
    tracer = OpenTelemetryTracer(
        service_name="organon-test",
        span_exporter=exporter,
    )

    with tracer.start_as_current_span("rag_query", attributes={"top_k": 5}) as span:
        span.set_attribute("tenant_id", "t1")

    with pytest.raises(RuntimeError):
        with tracer.start_as_current_span("failing_op"):
            raise RuntimeError("boom")

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].name == "rag_query"
    assert spans[0].attributes["top_k"] == 5
    assert spans[1].attributes["exception.type"] == "RuntimeError"
    tracer.close()


def test_langfuse_and_arize_phoenix_tracers_and_registration():
    registry = Registry()
    register_tracing_providers(registry)
    assert {"standard", "opentelemetry", "langfuse", "arize_phoenix", "phoenix"}.issubset(
        set(registry.list_providers("tracing"))
    )

    # Langfuse HTTP ingestion export
    langfuse_payloads = []

    def lf_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/public/ingestion"
        assert request.headers["authorization"].startswith("Basic ")
        langfuse_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(status_code=207, json={"successes": []})

    lf = LangfuseTracer(public_key="pk-1", secret_key="sk-1", host="https://lf.local")
    lf.client = httpx.Client(
        base_url=lf.host,
        auth=(lf.public_key, lf.secret_key),
        transport=httpx.MockTransport(lf_handler),
    )

    with lf.start_as_current_span("rag_query", attributes={"top_k": 3}):
        with lf.start_as_current_span("document_retrieval"):
            pass

    flushed = lf.flush()
    assert flushed == 3  # 1 trace-create + 2 span-create events
    event_types = [e["type"] for e in langfuse_payloads[0]["batch"]]
    assert event_types.count("trace-create") == 1
    assert event_types.count("span-create") == 2
    lf.close()

    # Arize Phoenix OTLP HTTP export
    phoenix_payloads = []

    def px_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/traces"
        phoenix_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(status_code=200, json={})

    px = ArizePhoenixTracer(endpoint="http://phoenix.local:6006", project_name="organon-eval")
    px.client = httpx.Client(
        base_url=px.endpoint,
        transport=httpx.MockTransport(px_handler),
    )
    with px.start_as_current_span("document_retrieval"):
        pass

    assert px.flush() == 1
    otlp = phoenix_payloads[0]
    span_attrs = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    assert {"key": "openinference.span.kind", "value": {"stringValue": "RETRIEVER"}} in span_attrs
    px.close()


def test_cost_estimator_and_security_anomaly_detector():
    estimator = CostEstimator()
    cost = estimator.estimate_usd("gpt-4o-mini", TokenUsage(1000, 500, 1500))
    assert cost == pytest.approx(0.00015 + 0.00030)
    assert estimator.estimate_usd("local-llama", TokenUsage(100, 50, 150)) == 0.0

    detector = SecurityAnomalyDetector(window_seconds=60.0, threshold=3)
    assert detector.record("AuthorizationError", scope_key="t1") is None
    assert detector.record("AuthorizationError", scope_key="t1") is None
    alert = detector.record("AuthorizationError", scope_key="t1")
    assert alert is not None
    assert alert.count_in_window == 3


@pytest.mark.asyncio
async def test_engine_records_telemetry_cost_anomalies_evaluation_and_feedback():
    metrics = StandardMetricsProvider()
    logger = MagicMock()
    vector_store = AsyncMock()
    vector_store.search.return_value = [
        VectorSearchResult(
            id="doc-1",
            document="ORGANON provides modular RAG retrieval and PostgreSQL metadata versioning.",
            score=0.92,
            metadata={"document_id": "doc-1"},
        )
    ]
    embedder = AsyncMock()
    embedder.embed_query.return_value = [0.1, 0.2]

    llm = AsyncMock()
    llm.generate.return_value = GenerationResponse(
        content="ORGANON provides modular RAG retrieval and PostgreSQL metadata versioning [1].",
        model="gpt-4o-mini",
        usage=TokenUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250),
    )

    engine = OrganonEngine(
        security_manager=_make_security(),
        vector_store=vector_store,
        embedding_provider=embedder,
        llm_provider=llm,
        logger=logger,
        metrics=metrics,
        anomaly_detector=SecurityAnomalyDetector(window_seconds=60.0, threshold=2),
    )

    result = await engine.query({"token": "ok"}, "What does ORGANON provide?")
    assert result.latency_ms is not None and result.latency_ms >= 0.0
    assert result.estimated_cost_usd == pytest.approx(0.00006)

    snap = metrics.snapshot()
    assert snap["counters"]["organon.llm.total_tokens{'model': 'gpt-4o-mini'}"] == 250.0
    assert "organon.query.latency_ms" in snap["histograms"]
    assert "organon.retrieval.latency_ms" in snap["histograms"]

    # Evaluation suite on grounded vs ungrounded responses.
    good_report = engine.evaluate_query_result(
        "What does ORGANON provide?",
        result,
        expected_document_ids=("doc-1",),
    )
    assert good_report.passed is True
    assert good_report.overall_score > 0.7

    bad_case = EvaluationCase(
        query="What is the capital of Mars?",
        answer="Olympus City is the capital [9].",
        retrieved_chunks=result.retrieved_chunks,
        citations=result.citations,
    )
    bad_report = EvaluationSuite(
        [
            RetrievalRelevanceEvaluator(),
            GroundednessEvaluator(),
            CitationValidationEvaluator(),
        ]
    ).evaluate(bad_case)
    assert bad_report.passed is False

    # User feedback recording & tenant isolation.
    fb = await engine.record_feedback(
        {"token": "ok"},
        query="What does ORGANON provide?",
        answer=result.answer,
        rating=5,
        comment="Accurate and well-cited.",
        citations=result.citations,
    )
    assert fb.tenant_id == "tenant-obs"
    summary = await engine.feedback_store.summary("tenant-obs")
    assert summary["count"] == 1
    assert summary["average_rating"] == 5.0
    assert await engine.feedback_store.list_for_tenant("other-tenant") == []

    with pytest.raises(ValidationError):
        await engine.record_feedback({"token": "ok"}, "q", "a", rating=99)

    # Security anomaly detection burst (threshold=2) triggers metric + warning log.
    for _ in range(2):
        with pytest.raises(AuthenticationError):
            await engine.retrieve_documents({"token": "bad"}, "Hello")

    snap_after = metrics.snapshot()
    assert snap_after["counters"]["organon.security.anomaly_detected{'kind': 'AuthenticationError'}"] == 1.0
    logger.warning.assert_any_call(
        "Security anomaly threshold reached.",
        context={
            "event": "security.anomaly_detected",
            "kind": "AuthenticationError",
            "scope_key": "global",
            "count": 2,
            "threshold": 2,
        },
    )


@pytest.mark.asyncio
async def test_application_wires_metrics_and_opentelemetry(monkeypatch):
    metadata_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    vector_store = MagicMock(connect=AsyncMock(), close=AsyncMock())
    embedding_provider = MagicMock(connect=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr("core.application.create_metadata_store", lambda **kw: metadata_store)
    monkeypatch.setattr("core.application.create_vector_store", lambda **kw: vector_store)
    monkeypatch.setattr("core.application.create_embedding_provider", lambda **kw: embedding_provider)

    config = parse_config(
        {
            "metadata_store": {"provider": "postgresql", "config": {"database_url": "postgresql+asyncpg://u:p@db/app"}},
            "vector_store": {"provider": "chroma", "config": {}},
            "embedding": {"provider": "sentence_transformers", "config": {}},
            "observability": {
                "enabled": True,
                "tracing": {"enabled": True, "provider": "opentelemetry", "config": {"service_name": "organon"}},
                "metrics": {"enabled": True, "provider": "standard"},
            },
        }
    )

    app = Organon(config=config, security_manager=MagicMock())
    await app.initialize()

    assert isinstance(app.observability_manager.tracer, OpenTelemetryTracer)
    assert isinstance(app.observability_manager.metrics, StandardMetricsProvider)
    assert app.engine.metrics is app.observability_manager.metrics

    await app.close()
