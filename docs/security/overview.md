# Security Architecture

ORGANON treats security as a mandatory, fail-closed cross-cutting boundary across ingestion, retrieval, caching, generation, and API access.

## Defense Layers

1. **Authentication (`core/security/providers/`):**
   - `api_key` (`APIKeyAuthenticationProvider`): Hashes keys with SHA-256 and compares digests with constant-time semantics mapped to `UserContext`.
   - `jwt` (`JWTAuthenticationProvider`): Verifies signed bearer tokens (`HS256`, `HS384`, `HS512`) and extracts `user_id`, `tenant_id`, `permissions`, and `roles`.
2. **Action Authorization (`permissions.py`, `rbac.py`):**
   - Enforces action gates such as `"document:write"` on ingestion and `"document:read"` on retrieval/query/stream/feedback.
3. **Resource ACL Enforcement (`resource_acl.py`):**
   - Required by `SecurityManager.authorize_resources()` and `SecurityManager.filter_authorized_resources()`.
   - Missing providers or provider errors **fail closed** (`AuthorizationError`) and never leak unauthorized document IDs or chunks into LLM prompts or citations.
   - Supports programmatic `in_memory_acl` and YAML-friendly `tenant_acl` (`TenantScopedResourceACLProvider`).
4. **Input & Content Protection:**
   - Preprocessors: `security_scanner` flags risky payloads; `pii_redaction` scrubs emails, phones, SSNs, and API/secret tokens before indexing.
   - `QueryGuardrail`: Checks incoming queries for prompt-injection patterns (`strict_prompt_injection`) and redacts PII/secrets when configured.
   - Context escaping: `ContextBuilder` escapes context tag delimiters to resist breakout attacks.
5. **Output & Streaming Validation (`output_validator.py`):**
   - Validates full responses and sanitizes streamed deltas incrementally via `StreamingTextSanitizer`.
6. **Audit Logging (`audit.py`):**
   - `SecurityAuditLogger` emits structured events on authentication results, authorization denials, and resource ACL filtering without exposing raw document text.
