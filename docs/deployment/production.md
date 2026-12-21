# Production Checklist

Use this checklist before promoting ORGANON to shared, staging, or production environments.

## 1. Transport Security (`require_tls: true`)

Enable strict TLS enforcement in your production YAML configuration:

```yaml
security:
  require_tls: true
```

When enabled, `OrganonConfig.validate()` rejects:
- Plaintext `http://` vector store, embedding, LLM, or cache URLs
- Plaintext `redis://` cache URLs (use `rediss://`)
- PostgreSQL `database_url` values missing `ssl=` or `sslmode=`

## 2. Secrets & Authentication

- Store database passwords, API keys, JWT signing secrets, and LLM keys in your secret manager or container runtime environment — never commit them.
- Replace static development API keys from `config.local.yaml` with environment-injected credentials or `jwt` authentication (`JWTAuthenticationProvider`).
- Configure strict per-tenant and per-role rules in `security.resource_authorization` (`tenant_acl` or a backing `ResourceAuthorizationProvider`).

## 3. Database & Schema Migrations

- Run `python -m core migrate` as a pre-deploy job (or keep `ORGANON_RUN_MIGRATIONS=true` on a single migration controller) before rolling application replicas.
- Ensure `postgresql` connection pools and database backups cover both PostgreSQL metadata (`documents`, `document_versions`) and your vector store index.

## 4. Network Exposure & Reverse Proxy

- Terminate TLS at your ingress/load balancer and bind internal app containers appropriately.
- Expose `/health` for liveness probes and `/ready` for readiness probes (`503` when uninitialized or closed).

## 5. Observability & Guardrails

- Enable `observability.enabled: true` and connect `opentelemetry`, `langfuse`, or `arize_phoenix` tracing for latency, token usage, cost estimation, and security anomaly monitoring.
- Tune `retrieval.min_relevance_score`, `retrieval.strict_prompt_injection`, `security.redact_query_pii`, and `security.redact_query_secrets` to match your domain risk tolerance.
