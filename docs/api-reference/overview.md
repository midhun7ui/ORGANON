# API & CLI Reference

## REST & SSE HTTP Endpoints ([Organon/core/api/](../../Organon/core/api/))

Served via `FastAPI` (or `OrganonASGIApp` fallback when `fastapi` is omitted). All `/v1/*` routes require `X-API-Key` or `Authorization: Bearer <token>`.

| Method & Path | Auth | Request / Response Summary |
| :--- | :--- | :--- |
| `GET /health` | Public | Returns lifecycle state and initialized provider readiness (`200`) |
| `GET /ready` | Public | Returns `200` when initialized cleanly, or `503` if uninitialized/closed |
| `POST /v1/ingest` | Required (`document:write`) | `IngestRequest` (`source`, `document_id`, optional `loader`, `chunker`, `metadata`) → `IngestResponse` |
| `POST /v1/ingest/batch` | Required (`document:write`) | `IngestBatchRequest` (`items`, optional `loader`, `chunker`, `max_concurrency`) → `IngestBatchResponse` |
| `POST /v1/query` | Required (`document:read`) | `QueryRequest` (`query`, optional `top_k`, `filters`, `system_prompt`, `temperature`, `max_tokens`, `rerank_depth`, `reranker_top_n`, `evaluate`) → `QueryResponse` |
| `POST /v1/query/stream` | Required (`document:read`) | Same `QueryRequest` schema; streams `text/event-stream` (`data:` SSE events) |
| `POST /v1/feedback` | Required (`document:read`) | `FeedbackRequest` (`query`, `answer`, `rating`, optional `comment`) → `FeedbackResponse` (`201 Created`) |

### Error Status Mapping (`OrganonAPIService.map_exception`)

- `401` — `AuthenticationError` / missing credentials
- `403` — `AuthorizationError` / `SecurityError`
- `404` — `DocumentNotFoundError`
- `400` — `ValidationError` / `IngestionError`
- `502` — `RetrievalError` / `GenerationError` / `ProviderError`
- `503` — `ConfigurationError`
- `500` — Unhandled internal failure

## CLI Commands ([Organon/core/cli/main.py](../../Organon/core/cli/main.py))

Invoke as `organon <command>` (inside Docker or editable install) or `PYTHONPATH=Organon python -m core <command>`:

| Command | Key Options |
| :--- | :--- |
| `organon ingest` | `--source`/`-s`, `--document-id`/`-d`, `--config`/`-c`, `--loader`, `--chunker`, `--api-key`, `--token`, `--json` |
| `organon query` | `--query`/`-q`, `--config`/`-c`, `--top-k`/`-k`, `--stream`, `--evaluate`, `--api-key`, `--token`, `--json` |
| `organon serve` | `--config`/`-c` (`config.yaml`), `--host` (`127.0.0.1`), `--port` (`8080`) |
| `organon migrate` | `--revision`/`-r` (`head`), `--alembic-ini` (`alembic.ini`), `--downgrade`, `--env-file` (`organon.env`) |
| `organon health` | `--config`/`-c` (`config.yaml`) |

Credentials can be passed via `--api-key` / `--token` or environment variables `ORGANON_API_KEY` / `ORGANON_TOKEN`.
