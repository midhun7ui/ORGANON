# Multi-Tenancy & Resource ACLs

## Tenant Isolation Guarantees

Every operation in ORGANON is bound to the authenticated caller's `UserContext.tenant_id`:

- **Vector Stores:** Reserved metadata validation (`core/vectorstores/validation.py`) blocks caller-supplied `tenant_id` and `organon_document_id` keys. Queries and deletions always apply strict tenant filtering.
- **Metadata Store:** Document and version records in PostgreSQL are partitioned and queried by `tenant_id`.
- **Caches:** Both `InMemoryCacheProvider`/`RedisCacheProvider` keys and `SemanticCache` buckets are scoped by `tenant_id`. Semantic cache hits re-check resource ACL authorization before returning cached answers.
- **Per-Tenant Configuration:** `OrganonConfig.tenants` lets operators override `default_top_k`, `min_relevance_score`, `rerank_depth`, `reranker_top_n`, `system_prompt`, `temperature`, `max_tokens`, `chunker`, and `preprocessors` per tenant without code changes.

## Configuring YAML Resource ACLs (`tenant_acl`)

Use `TenantScopedResourceACLProvider` (`provider: tenant_acl`) when configuring resource ACLs directly in YAML:

```yaml
security:
  authentication:
    provider: api_key
    config:
      keys:
        "${ORGANON_API_KEY}":
          user_id: service-user
          tenant_id: acme
          permissions: ["document:read", "document:write"]
          roles: ["editor"]
  authorization:
    provider: permissions
    config: {}
  resource_authorization:
    provider: tenant_acl
    config:
      rules:
        - tenant_id: "acme"
          resource_type: "document"
          resource_id: "*"
          principal_type: "role"
          principal_id: "editor"
          actions: ["document:read", "document:write"]
```

> [!IMPORTANT]
> Even if a rule sets `tenant_id: "*"`, `TenantScopedResourceACLProvider` always verifies `user.tenant_id == resource.tenant_id` first — cross-tenant access is unconditionally denied.
