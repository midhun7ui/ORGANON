import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from typer.testing import CliRunner

from core.api.app import create_api_app, create_fastapi_app
from core.api.asgi import OrganonASGIApp
from core.cli.main import app as cli_app
from core.config.schema import PipelineConfig
from core.engine.orchestrator import OrchestratedQueryResult, PipelineOrchestrator
from core.evaluation.models import EvaluationReport, MetricScore, UserFeedback
from core.exceptions import AuthenticationError, AuthorizationError, ConfigurationError, ValidationError
from core.generation.base import GenerationChunk, TokenUsage
from core.generation.models import QueryResult
from core.ingestion.models import BatchIngestionResult, IngestionResult
from core.retrieval.models import Citation


def _build_mock_orchestrator():
    orchestrator = MagicMock(spec=PipelineOrchestrator)
    orchestrator.app = MagicMock()
    orchestrator.app.config = MagicMock()
    orchestrator.app.config.pipeline = PipelineConfig(evaluate_responses=True)
    orchestrator.initialize = AsyncMock()
    orchestrator.close = AsyncMock()
    state = {"ready": False}

    async def _health():
        return {
            "status": "healthy" if state["ready"] else "uninitialized",
            "initialized": state["ready"],
            "closed": False,
            "providers": {"metadata_store": "ready"} if state["ready"] else {},
        }

    orchestrator.health_check = AsyncMock(side_effect=_health)

    async def _ingest(credentials, source, document_id, **kwargs):
        if credentials.get("api_key") == "bad":
            raise AuthenticationError("Invalid API key.")
        if document_id == "forbidden":
            raise AuthorizationError("Access denied.")
        return IngestionResult(
            document_id=document_id,
            tenant_id="tenant-api",
            version_id="ver-1",
            version_number=1,
            status="active",
            chunk_count=3,
            content_hash="abc123",
            redacted_count=1,
            security_flagged=False,
        )

    async def _ingest_batch(credentials, items, **kwargs):
        return BatchIngestionResult(
            total=len(items),
            succeeded=len(items),
            failed=0,
            results=[
                IngestionResult(
                    document_id=item.document_id,
                    tenant_id="tenant-api",
                    version_id="ver-1",
                    version_number=1,
                    status="active",
                    chunk_count=2,
                )
                for item in items
            ],
        )

    async def _ask(credentials, query, **kwargs):
        if credentials.get("api_key") == "bad":
            raise AuthenticationError("Invalid API key.")
        citations = [Citation(index=1, document_id="doc-1", score=0.92, version_id="ver-1", chunk_index=0)]
        qr = QueryResult(
            answer="ORGANON modular RAG answer [1].",
            citations=citations,
            sufficient_context=True,
            model="gpt-4o-mini",
            usage=TokenUsage(25, 10, 35),
            retrieval_count=1,
            top_score=0.92,
            latency_ms=12.4,
            estimated_cost_usd=0.00001,
        )
        rep = EvaluationReport(
            overall_score=0.95,
            passed=True,
            metrics=[MetricScore(name="groundedness", score=0.95, passed=True, details="ok")],
        )
        return OrchestratedQueryResult(query_result=qr, evaluation_report=rep)

    async def _stream_ask(credentials, query, **kwargs):
        citations = (Citation(index=1, document_id="doc-1", score=0.92),)
        yield GenerationChunk(delta="Streamed ")
        yield GenerationChunk(
            delta="answer [1].",
            finish_reason="stop",
            usage=TokenUsage(10, 5, 15),
            citations=citations,
        )

    async def _record_feedback(credentials, query, answer, rating, **kwargs):
        if rating not in {-1, 1, 2, 3, 4, 5}:
            raise ValidationError("Invalid rating.")
        return UserFeedback(
            query=query,
            answer=answer,
            rating=rating,
            tenant_id="tenant-api",
            user_id="user-1",
            comment=kwargs.get("comment"),
            feedback_id="fb-1",
        )

    orchestrator.ingest = AsyncMock(side_effect=_ingest)
    orchestrator.ingest_batch = AsyncMock(side_effect=_ingest_batch)
    orchestrator.ask = AsyncMock(side_effect=_ask)
    orchestrator.stream_ask = MagicMock(side_effect=_stream_ask)
    orchestrator.record_feedback = AsyncMock(side_effect=_record_feedback)
    return orchestrator, state


@pytest.mark.asyncio
async def test_api_endpoints_and_sse_streaming():
    orchestrator, state = _build_mock_orchestrator()
    api_app = create_api_app(orchestrator, manage_lifespan=False)
    assert isinstance(api_app, OrganonASGIApp)

    transport = httpx.ASGITransport(app=api_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Health vs readiness before initialize
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "uninitialized"

        r_not_ready = await client.get("/ready")
        assert r_not_ready.status_code == 503

        state["ready"] = True
        r_ready = await client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "healthy"

        # Auth required
        unauth = await client.post("/v1/ingest", json={"source": "a.txt", "document_id": "d1"})
        assert unauth.status_code == 401

        bad_auth = await client.post(
            "/v1/ingest",
            headers={"X-API-Key": "bad"},
            json={"source": "a.txt", "document_id": "d1"},
        )
        assert bad_auth.status_code == 401

        forbidden = await client.post(
            "/v1/ingest",
            headers={"X-API-Key": "ok"},
            json={"source": "a.txt", "document_id": "forbidden"},
        )
        assert forbidden.status_code == 403

        # Single and batch ingestion
        ing = await client.post(
            "/v1/ingest",
            headers={"X-API-Key": "ok"},
            json={"source": "a.txt", "document_id": "doc-1"},
        )
        assert ing.status_code == 200
        assert ing.json()["chunk_count"] == 3
        assert ing.json()["status"] == "active"

        batch = await client.post(
            "/v1/ingest/batch",
            headers={"Authorization": "Bearer jwt-tok"},
            json={"items": [{"source": "a.txt", "document_id": "d1"}, {"source": "b.txt", "document_id": "d2"}]},
        )
        assert batch.status_code == 200
        assert batch.json()["total"] == 2
        assert batch.json()["succeeded"] == 2

        # Query + evaluation response
        q = await client.post(
            "/v1/query",
            headers={"X-API-Key": "ok"},
            json={"query": "What is ORGANON?", "evaluate": True},
        )
        assert q.status_code == 200
        q_data = q.json()
        assert q_data["answer"] == "ORGANON modular RAG answer [1]."
        assert q_data["citations"][0]["document_id"] == "doc-1"
        assert q_data["evaluation"]["passed"] is True

        # Streaming SSE query
        stream_resp = await client.post(
            "/v1/query/stream",
            headers={"X-API-Key": "ok"},
            json={"query": "Stream please"},
        )
        assert stream_resp.status_code == 200
        lines = [line for line in stream_resp.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        first_event = json.loads(lines[0][len("data: "):])
        second_event = json.loads(lines[1][len("data: "):])
        assert first_event["delta"] + second_event["delta"] == "Streamed answer [1]."
        assert second_event["citations"][0]["document_id"] == "doc-1"

        # Feedback endpoint
        fb = await client.post(
            "/v1/feedback",
            headers={"X-API-Key": "ok"},
            json={"query": "q", "answer": "a", "rating": 5, "comment": "Great"},
        )
        assert fb.status_code == 201
        assert fb.json()["feedback_id"] == "fb-1"

        bad_fb = await client.post(
            "/v1/feedback",
            headers={"X-API-Key": "ok"},
            json={"query": "q", "answer": "a", "rating": 99},
        )
        assert bad_fb.status_code == 400


@pytest.mark.asyncio
async def test_asgi_lifespan_and_fastapi_optional_import():
    orchestrator, _ = _build_mock_orchestrator()
    asgi_app = OrganonASGIApp(orchestrator, manage_lifespan=True)

    messages = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]
    sent = []

    async def _receive():
        return messages.pop(0)

    async def _send(msg):
        sent.append(msg)

    await asgi_app({"type": "lifespan"}, _receive, _send)
    assert sent == [
        {"type": "lifespan.startup.complete"},
        {"type": "lifespan.shutdown.complete"},
    ]
    orchestrator.initialize.assert_awaited_once()
    orchestrator.close.assert_awaited_once()

    with pytest.raises(ConfigurationError, match="fastapi"):
        create_fastapi_app(orchestrator)


def test_cli_ingest_query_serve_migrate_and_health(tmp_path, monkeypatch):
    runner = CliRunner()
    orchestrator, state = _build_mock_orchestrator()
    state["ready"] = True

    @asynccontextmanager
    async def _ctx():
        await orchestrator.initialize()
        try:
            yield orchestrator
        finally:
            await orchestrator.close()

    orchestrator.__aenter__ = AsyncMock(side_effect=lambda: orchestrator)
    orchestrator.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "core.cli.main.PipelineOrchestrator.from_yaml",
        classmethod(lambda cls, path, **kw: orchestrator),
    )

    # 1. Help shows all required commands
    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("ingest", "query", "serve", "migrate", "health"):
        assert cmd in help_res.output

    # 2. organon ingest
    ing_res = runner.invoke(
        cli_app,
        ["ingest", "--source", "doc.txt", "--document-id", "doc-1", "--api-key", "ok", "--json"],
    )
    assert ing_res.exit_code == 0
    assert json.loads(ing_res.output)["status"] == "active"

    # 3. organon query (--json and --stream)
    q_res = runner.invoke(
        cli_app,
        ["query", "--query", "What is ORGANON?", "--evaluate", "--api-key", "ok", "--json"],
    )
    assert q_res.exit_code == 0
    q_json = json.loads(q_res.output)
    assert q_json["answer"] == "ORGANON modular RAG answer [1]."
    assert q_json["evaluation"]["passed"] is True

    qs_res = runner.invoke(
        cli_app,
        ["query", "--query", "Stream?", "--stream", "--api-key", "ok"],
    )
    assert qs_res.exit_code == 0
    assert "Streamed answer [1]." in qs_res.output

    # 4. organon serve
    uvicorn_calls = []
    monkeypatch.setattr(
        "core.cli.main.uvicorn.run",
        lambda app_obj, host, port: uvicorn_calls.append((app_obj, host, port)),
    )
    serve_res = runner.invoke(cli_app, ["serve", "--host", "127.0.0.1", "--port", "9090"])
    assert serve_res.exit_code == 0
    assert len(uvicorn_calls) == 1
    assert uvicorn_calls[0][1:] == ("127.0.0.1", 9090)

    # 5. organon migrate (upgrade and downgrade)
    alembic_calls = []
    monkeypatch.setattr(
        "core.cli.main.alembic_command.upgrade",
        lambda cfg, rev: alembic_calls.append(("upgrade", rev)),
    )
    monkeypatch.setattr(
        "core.cli.main.alembic_command.downgrade",
        lambda cfg, rev: alembic_calls.append(("downgrade", rev)),
    )
    ini_file = tmp_path / "alembic.ini"
    ini_file.write_text("[alembic]\nscript_location = Organon/migrations\n", encoding="utf-8")

    up_res = runner.invoke(cli_app, ["migrate", "--alembic-ini", str(ini_file), "--revision", "head"])
    assert up_res.exit_code == 0
    down_res = runner.invoke(
        cli_app,
        ["migrate", "--alembic-ini", str(ini_file), "--revision", "base", "--downgrade"],
    )
    assert down_res.exit_code == 0
    assert alembic_calls == [("upgrade", "head"), ("downgrade", "base")]

    # 6. organon health
    h_res = runner.invoke(cli_app, ["health"])
    assert h_res.exit_code == 0
    assert json.loads(h_res.output)["status"] == "healthy"
