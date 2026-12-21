# Observability & Evaluation

## Telemetry & Integrations (`Organon/core/observability/`)

- **Logging:** `StandardLogger` (`standard`) emits structured log records with safe `organon_context` metadata.
- **Metrics:** `StandardMetricsProvider` (`standard`) records pipeline counters and stage timings (ingestion, retrieval, generation, cache hits/misses, authorization denials).
- **Tracing:** Configurable tracer backend in `observability.tracing`:
  - `standard` (`StandardTracer`) — built-in zero-dependency span tracker
  - `opentelemetry` (`OpenTelemetryTracer`) — optional OpenTelemetry SDK adapter
  - `langfuse` (`LangfuseTracer`) — optional Langfuse trace adapter
  - `arize_phoenix` / `phoenix` (`ArizePhoenixTracer`) — optional Arize Phoenix / OpenInference adapter
- **Cost & Security Telemetry:** `CostEstimator` computes request token costs (`estimated_cost_usd`), while `SecurityAnomalyDetector` flags suspicious auth/ACL failure spikes (`core/observability/telemetry.py`).

## Evaluation & Feedback (`Organon/core/evaluation/`)

- `EvaluationSuite`: Computes automated quality scores (`retrieval_relevance`, `groundedness`, `citation_coverage`) and overall pass status when `evaluate=True` or `pipeline.evaluate_responses: true`.
- `InMemoryFeedbackStore`: Captures per-user query ratings and comments exposed via `PipelineOrchestrator.record_feedback()` and `POST /v1/feedback`.
