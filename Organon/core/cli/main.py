"""
ORGANON - Command Line Interface

Provides `organon ingest`, `organon query`, `organon serve`, `organon migrate`,
and `organon health` commands via Typer.
"""

import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer
import uvicorn
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from dotenv import load_dotenv

from core.api.app import create_api_app
from core.engine.orchestrator import PipelineOrchestrator

app = typer.Typer(
    name="organon",
    help="ORGANON — The Modular RAG Framework CLI",
    no_args_is_help=True,
)


def _resolve_credentials(
    api_key: str | None,
    token: str | None,
) -> dict[str, Any]:
    creds: dict[str, Any] = {}
    resolved_key = api_key or os.environ.get("ORGANON_API_KEY")
    resolved_token = token or os.environ.get("ORGANON_TOKEN")

    if resolved_key:
        creds["api_key"] = resolved_key
    if resolved_token:
        creds["token"] = resolved_token

    if not creds:
        raise typer.BadParameter(
            "Provide --api-key/--token or set ORGANON_API_KEY/ORGANON_TOKEN."
        )
    return creds


@app.command("ingest")
def ingest_command(
    source: str = typer.Option(..., "--source", "-s", help="File path or URL to ingest."),
    document_id: str = typer.Option(..., "--document-id", "-d", help="Logical document ID."),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to YAML config."),
    loader: str | None = typer.Option(None, "--loader", help="Explicit document loader name."),
    chunker: str | None = typer.Option(None, "--chunker", help="Explicit chunker strategy."),
    api_key: str | None = typer.Option(None, "--api-key", help="API key for authentication."),
    token: str | None = typer.Option(None, "--token", help="Bearer/JWT token for authentication."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Ingest a document through the configured ORGANON pipeline."""

    credentials = _resolve_credentials(api_key, token)

    async def _run() -> Any:
        async with PipelineOrchestrator.from_yaml(config) as orchestrator:
            return await orchestrator.ingest(
                credentials=credentials,
                source=source,
                document_id=document_id,
                loader=loader,
                chunker=chunker,
            )

    try:
        result = asyncio.run(_run())
    except Exception as exc:
        typer.echo(f"Ingestion failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(asdict(result), indent=2))
    else:
        typer.echo(
            f"Ingested document '{result.document_id}' "
            f"(version={result.version_id}, status={result.status}, chunks={result.chunk_count})"
        )


@app.command("query")
def query_command(
    query: str = typer.Option(..., "--query", "-q", help="Question to answer."),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to YAML config."),
    top_k: int | None = typer.Option(None, "--top-k", "-k", help="Number of context chunks."),
    stream: bool = typer.Option(False, "--stream", help="Stream tokens as they arrive."),
    evaluate: bool = typer.Option(False, "--evaluate", help="Run automated RAG evaluation."),
    api_key: str | None = typer.Option(None, "--api-key", help="API key for authentication."),
    token: str | None = typer.Option(None, "--token", help="Bearer/JWT token for authentication."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON output (non-streaming)."),
) -> None:
    """Query ORGANON with retrieval, security enforcement, and LLM generation."""

    credentials = _resolve_credentials(api_key, token)

    async def _run_query() -> Any:
        async with PipelineOrchestrator.from_yaml(config) as orchestrator:
            if stream:
                chunks = []
                async for chunk in orchestrator.stream_ask(
                    credentials=credentials,
                    query=query,
                    top_k=top_k,
                ):
                    if chunk.delta:
                        typer.echo(chunk.delta, nl=False)
                    chunks.append(chunk)
                typer.echo("")
                if chunks and chunks[-1].citations:
                    typer.echo("Sources:")
                    for cit in chunks[-1].citations:
                        typer.echo(f"  [{cit.index}] {cit.document_id} (score={cit.score:.3f})")
                return None

            return await orchestrator.ask(
                credentials=credentials,
                query=query,
                top_k=top_k,
                evaluate=evaluate,
            )

    try:
        outcome = asyncio.run(_run_query())
    except Exception as exc:
        typer.echo(f"Query failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if outcome is None:
        return

    qr = outcome.query_result
    if json_output:
        payload = {
            "answer": qr.answer,
            "sufficient_context": qr.sufficient_context,
            "citations": [asdict(c) for c in qr.citations],
            "model": qr.model,
            "latency_ms": qr.latency_ms,
            "estimated_cost_usd": qr.estimated_cost_usd,
            "evaluation": (
                {
                    "overall_score": outcome.evaluation_report.overall_score,
                    "passed": outcome.evaluation_report.passed,
                    "metrics": [asdict(m) for m in outcome.evaluation_report.metrics],
                }
                if outcome.evaluation_report is not None
                else None
            ),
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    typer.echo(qr.answer)
    if qr.citations:
        typer.echo("\nCitations:")
        for cit in qr.citations:
            typer.echo(f"  [{cit.index}] {cit.document_id} (score={cit.score:.3f})")
    if outcome.evaluation_report is not None:
        typer.echo(
            f"\nEvaluation: score={outcome.evaluation_report.overall_score:.3f}, "
            f"passed={outcome.evaluation_report.passed}"
        )


@app.command("serve")
def serve_command(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to YAML config."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8080, "--port", help="Bind port."),
) -> None:
    """Start the ORGANON HTTP REST & SSE API server."""

    orchestrator = PipelineOrchestrator.from_yaml(config)
    api_app = create_api_app(orchestrator, manage_lifespan=True)
    uvicorn.run(api_app, host=host, port=port)


@app.command("migrate")
def migrate_command(
    revision: str = typer.Option("head", "--revision", "-r", help="Target Alembic revision."),
    alembic_ini: Path = typer.Option(Path("alembic.ini"), "--alembic-ini", help="Path to alembic.ini."),
    downgrade: bool = typer.Option(False, "--downgrade", help="Downgrade instead of upgrade."),
    env_file: Path | None = typer.Option(Path("organon.env"), "--env-file", help="Optional .env fallback file."),
) -> None:
    """Run Alembic PostgreSQL metadata schema migrations."""

    if not alembic_ini.is_file():
        typer.echo(f"Alembic config not found: {alembic_ini}", err=True)
        raise typer.Exit(code=1)

    if env_file is not None and env_file.is_file():
        load_dotenv(env_file, override=False)

    cfg = AlembicConfig(str(alembic_ini))
    try:
        if downgrade:
            alembic_command.downgrade(cfg, revision)
        else:
            alembic_command.upgrade(cfg, revision)
    except Exception as exc:
        typer.echo(f"Migration failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    action = "Downgraded" if downgrade else "Upgraded"
    typer.echo(f"{action} ORGANON metadata database to revision '{revision}'.")


@app.command("health")
def health_command(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to YAML config."),
) -> None:
    """Initialize configured providers and report application health."""

    async def _run() -> dict[str, Any]:
        async with PipelineOrchestrator.from_yaml(config) as orchestrator:
            return await orchestrator.health_check()

    try:
        status = asyncio.run(_run())
    except Exception as exc:
        typer.echo(f"Health check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(status, indent=2))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
