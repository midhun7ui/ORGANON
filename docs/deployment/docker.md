# Docker Deployment

ORGANON ships with two Compose layouts and a non-root container image.

## Services Overview ([docker-compose.yml](../../docker-compose.yml))

| Service | Image / Build | Port | Purpose |
| :--- | :--- | :--- | :--- |
| `postgres` | `postgres:17` | `127.0.0.1:${ORGANON_DB_PORT:-5432}:5432` | Metadata and document version store with `pg_isready` healthcheck |
| `chroma` | `chromadb/chroma:1.4.1` | `127.0.0.1:8000:8000` | Vector database persisting to `chroma_data` volume |
| `redis` | `redis:7-alpine` | `127.0.0.1:${ORGANON_REDIS_PORT:-6380}:6379` | Optional cache backend (`--profile cache`) |
| `organon-api` | Built from `Dockerfile` | `127.0.0.1:${ORGANON_API_PORT:-8080}:8080` | FastAPI + Uvicorn server mounting `config.local.yaml` |

## Common Operations

```bash
# Start full stack (Postgres + Chroma + API)
docker compose --env-file organon.env up -d --build

# Include Redis cache service
docker compose --env-file organon.env --profile cache up -d --build

# Start only backing databases (for host-side CLI / pytest integration tests)
docker compose --env-file organon.env up -d postgres chroma
# Or use the infra-only compose file:
docker compose --env-file organon.env -f Organon/docker-compose.yml up -d
```

## Entrypoint Behavior ([scripts/docker-entrypoint.sh](../../scripts/docker-entrypoint.sh))

1. When `ORGANON_RUN_MIGRATIONS=true`, retries `python -m core migrate --alembic-ini /app/alembic.ini` up to `ORGANON_MIGRATE_RETRIES` (default `10`) times before startup.
2. Starts `python -m core serve --config "${ORGANON_CONFIG_PATH:-/app/config.yaml}" --host 0.0.0.0 --port 8080` unless overridden by explicit container arguments.
3. Container `HEALTHCHECK` probes `http://127.0.0.1:8080/health`.
