# Security Policy

## Security Architecture Summary

ORGANON enforces a fail-closed, multi-tenant security posture across ingestion, storage, caching, retrieval, and generation:

- **Fail-Closed Authentication & Authorization:** All engine and API ingestion, retrieval, query, streaming, and feedback operations authenticate requests via registered `AuthenticationProvider` implementations (`api_key`, `jwt`), enforce action permissions/roles (`permissions`, `rbac`), and require explicit `ResourceAuthorizationProvider` enforcement (`in_memory_acl`, `tenant_acl`) on document operations. Missing providers or provider failures deny access (`AuthorizationError` / HTTP `403`).
- **Tenant Isolation:** Vector metadata, PostgreSQL document versions, semantic/response caches, and resource ACL decisions are strictly scoped to the authenticated caller's `tenant_id`. Caller-supplied metadata cannot override reserved `tenant_id` or `organon_document_id` fields.
- **Prompt Injection & Context Breakout Protection:** Retrieved document chunks are escaped before prompt injection, validated through `QueryGuardrail`, and constrained by explicit context sufficiency checks (`sufficient_context=False` skips LLM calls without fabricating citations).
- **PII & Secret Redaction:** `PIIRedactionPreprocessor` and query/stream sanitizers redact PII (emails, phone numbers, SSNs) and credentials/tokens during ingestion and generation.
- **Transport Security:** Set `security.require_tls: true` in production configurations to reject plaintext `http://`, `redis://`, and unencrypted `database_url` connections at startup.
- **Audit Logging:** Security decisions (authentication failures, authorization denials, resource filtering) emit structured events through `SecurityAuditLogger`.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a public issue:

1. Avoid posting exploit details, sensitive configurations, or credentials in public trackers or pull requests.
2. Contact the maintainers privately through the repository security advisory channel or repository owner contact with:
   - Affected component or provider
   - Reproduction steps or proof of concept
   - Expected vs. actual security boundary behavior
3. Include only minimal synthetic test inputs.

## Production Hardening Checklist

- Replace local development API keys and PostgreSQL passwords from `.env.example` / `config.local.yaml` with secret-manager-injected credentials.
- Enable `security.require_tls: true` and configure TLS on PostgreSQL (`?ssl=require`), vector store endpoints (`https://`), and Redis (`rediss://`).
- Never commit `.env`, `organon.env`, or files containing real API tokens or signing secrets.
- Configure tenant-specific or JWT identity providers rather than static shared keys for multi-user deployments.
