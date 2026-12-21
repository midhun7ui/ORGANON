# Ingestion Pipeline

ORGANON's ingestion pipeline transforms raw files or URLs into sanitized, versioned, tenant-scoped chunks indexed across PostgreSQL metadata and the configured vector store ([Organon/core/ingestion/pipeline.py](../../Organon/core/ingestion/pipeline.py)).

## Supported Document Loaders

| Name | Class | Formats / Source |
| :--- | :--- | :--- |
| `text` | `TextLoader` | `.txt` plain text files |
| `markdown` | `MarkdownLoader` | `.md` / `.markdown` files |
| `pdf` | `PDFLoader` | `.pdf` documents (requires `pypdf`) |
| `docx` | `DocxLoader` | `.docx` documents (requires `python-docx`) |
| `web` | `WebPageLoader` | `http://` / `https://` web pages (uses `httpx` + `beautifulsoup4`) |

## Built-In Preprocessors

1. `security_scanner` (`SecurityScannerPreprocessor`) — Flags suspicious/malicious patterns (`security_flagged`).
2. `pii_redaction` (`PIIRedactionPreprocessor`) — Redacts emails, phone numbers, SSNs, and credential tokens while counting redactions (`redacted_count`).
3. `text_normalizer` (`TextNormalizationPreprocessor`) — Normalizes whitespace and formatting before chunking.

## Chunking Strategies

| Strategy | Behavior |
| :--- | :--- |
| `fixed_size` | Fixed window size with configurable overlap |
| `recursive` | Recursive separator splitting with `min_chunk_size` coalescing |
| `structure_aware` | Heading-boundary splitting respecting Markdown code fences and section metadata |
| `semantic` | Embedding-similarity boundary detection (`chunk()` and async `achunk()`) |

## Batch Ingestion & Versioning

- Every ingested document computes a SHA-256 `content_hash` and tracks version lifecycle (`PENDING` → `ACTIVE` or `FAILED`) in PostgreSQL.
- `PipelineOrchestrator.ingest_batch()` bounds parallel document processing with `ingestion.max_concurrency`.
- Successful tenant ingestion invalidates that tenant's `SemanticCache` entries automatically.
