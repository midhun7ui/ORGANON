# Quickstart

Get ORGANON running locally in under two minutes with Docker Compose.

## 1. Prepare Environment Variables

```bash
cp .env.example organon.env
```

Review [organon.env](../../.env.example):
- If host PostgreSQL already occupies port `5432`, set `ORGANON_DB_PORT=5433` and update `ORGANON_DATABASE_URL` to use port `5433`.
- Set `ORGANON_LLM_BASE_URL`, `ORGANON_LLM_MODEL`, and `ORGANON_LLM_API_KEY` if connecting an Ollama, vLLM, or OpenAI-compatible server.

## 2. Start the Stack

```bash
docker compose --env-file organon.env up -d --build
docker compose --env-file organon.env ps
```

The API container automatically runs Alembic migrations (`ORGANON_RUN_MIGRATIONS=true`), initializes [config.local.yaml](../../config.local.yaml), and listens on `http://127.0.0.1:8080`.

## 3. Ingest & Query via REST API

```bash
curl -s http://127.0.0.1:8080/health

curl -s -X POST http://127.0.0.1:8080/v1/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: organon-local-dev-key" \
  -d '{"source": "/app/requirements.txt", "document_id": "quickstart-doc"}'

curl -s -X POST http://127.0.0.1:8080/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: organon-local-dev-key" \
  -d '{"query": "Which database packages are listed?", "top_k": 5}'
```

## 4. Python SDK Example

```python
import asyncio
from core.engine.orchestrator import PipelineOrchestrator

async def main() -> None:
    credentials = {"api_key": "organon-local-dev-key"}
    async with PipelineOrchestrator.from_yaml("config.local.yaml") as orchestrator:
        outcome = await orchestrator.ask(
            credentials=credentials,
            query="What is ORGANON?",
            top_k=5,
        )
        print(outcome.query_result.answer)

asyncio.run(main())
```
