# ORGANON --- The Modular RAG Framework

A modular, provider-agnostic Retrieval-Augmented Generation (RAG)
framework built in Python.

## Architecture

```{=html}
<!-- Keep the existing ORGANON architecture image directly below this heading. -->
```
```{=html}
<!-- Example: ![ORGANON Architecture](docs/Architecture/architecture.png) -->
```
## Installation & Quick Start

### Prerequisites

-   Python 3.12+ (use the version specified by the project configuration
    if different)
-   Git
-   Docker Engine and Docker Compose plugin
-   pip

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR_USERNAME/ORGANON.git
cd ORGANON
```

Replace the URL with your actual repository URL.

### 2. Create and activate a virtual environment

**Linux / macOS**

``` bash
python3 -m venv .env
source .env/bin/activate
```

**Windows PowerShell**

``` powershell
py -m venv .env
.\\.env\\Scripts\\Activate.ps1
```

**Windows Command Prompt**

``` bat
py -m venv .env
.env\\Scripts\\activate.bat
```

Verify:

``` bash
python --version
python -m pip --version
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file:

``` bash
cp .env.example organon.env
```

On Windows:

``` powershell
Copy-Item .env.example organon.env
```

Edit `organon.env` and configure the variables supported by your
repository. Common LLM settings include:

  Variable                 Purpose
  ------------------------ ------------------------------------
  `ORGANON_LLM_BASE_URL`   OpenAI-compatible LLM API endpoint
  `ORGANON_LLM_MODEL`      Model identifier
  `ORGANON_LLM_API_KEY`    Provider API key

**Google Gemini (OpenAI-compatible endpoint)**

``` env
ORGANON_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
ORGANON_LLM_MODEL=your-supported-gemini-model
ORGANON_LLM_API_KEY=your-gemini-api-key
```

**Ollama**

``` env
ORGANON_LLM_BASE_URL=http://host.docker.internal:11434/v1
ORGANON_LLM_MODEL=llama3.2
ORGANON_LLM_API_KEY=ollama
```

**Other OpenAI-compatible providers**

``` env
ORGANON_LLM_BASE_URL=https://your-provider.example/v1
ORGANON_LLM_MODEL=your-model-name
ORGANON_LLM_API_KEY=your-api-key
```

Use the exact variable names and supported values from `.env.example`
and `docker-compose.yml`. Never commit `organon.env` or expose API keys.

### 5. Review the YAML configuration

The repository includes configuration examples such as
`config.example.yaml` and `config.local.yaml`. Review the active
configuration and ensure provider names, database settings, model
details, and retrieval options match your environment.

## Run with Docker

Start the services:

``` bash
docker compose --env-file organon.env up -d --build
```

Check containers:

``` bash
docker compose ps
```

View logs:

``` bash
docker compose logs -f
```

Check API health:

``` bash
curl -i http://127.0.0.1:8080/health
curl -i http://127.0.0.1:8080/ready
```

Stop services:

``` bash
docker compose --env-file organon.env down
```

To also delete Compose-managed volumes:

``` bash
docker compose --env-file organon.env down -v
```

**Warning:** `down -v` deletes persistent database and vector-store data
stored in Compose volumes.

## First RAG workflow

The following examples illustrate the API workflow. Confirm the exact
request schema and authentication header in your version of the API
before using them. Replace `YOUR_API_KEY` with your configured key;
never use a development key in production.

### Ingest a document

``` bash
curl -X POST http://127.0.0.1:8080/v1/ingest \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: YOUR_API_KEY" \\
  -d '{
    "source": "path-or-supported-source",
    "document_id": "my-first-document"
  }'
```

### Query the knowledge base

``` bash
curl -X POST http://127.0.0.1:8080/v1/query \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: YOUR_API_KEY" \\
  -d '{
    "query": "What does this document explain?",
    "top_k": 5
  }'
```

## CLI usage

Use the built-in help to inspect the commands and options available in
your installed version:

``` bash
organon --help
organon ingest --help
organon query --help
```

Example ingestion:

``` bash
organon ingest \\
  --source ./path/to/document.md \\
  --document-id my-document \\
  --config ./config.yaml \\
  --api-key YOUR_API_KEY \\
  --json
```

Example query:

``` bash
organon query \\
  --query "Summarize the key points in the document." \\
  --config ./config.yaml \\
  --top-k 5 \\
  --api-key YOUR_API_KEY \\
  --json
```

## Core capabilities

### Document ingestion

-   Document loading and normalization.
-   Content preprocessing and cleaning.
-   Chunking and embedding generation.
-   Vector and metadata storage.
-   Document versioning and ingestion status tracking.

### Retrieval

-   Dense vector retrieval.
-   BM25 sparse retrieval.
-   Hybrid retrieval and result fusion.
-   Optional reranking.
-   Tenant-aware retrieval and metadata filtering.

### Generation

-   Context construction.
-   LLM provider integration.
-   Answer validation and context-sufficiency handling.

### Security

-   API authentication and authorization.
-   Tenant isolation and access controls.
-   Input guardrails and sensitive-data handling.
-   Audit and security observability features, depending on configured
    components.

### Provider architecture

ORGANON uses provider interfaces so supported implementations can be
selected through configuration. Refer to the codebase and configuration
examples for the providers available in your version.

## Project structure

``` text
ORGANON/
├── Organon/
│   └── core/
│       ├── api/
│       ├── documents/
│       ├── engine/
│       ├── generation/
│       ├── ingestion/
│       ├── retrieval/
│       ├── security/
│       └── vectorstores/
├── docs/
│   ├── Architecture/
│   └── decision/
├── tests/
├── config.example.yaml
├── config.local.yaml
├── docker-compose.yml
├── requirements.txt
└── README.md
```

The directory layout may evolve as the project develops.

## Troubleshooting

  -----------------------------------------------------------------------
  Problem                             What to check
  ----------------------------------- -----------------------------------
  Python or pip uses the wrong        Activate `.env`; verify
  environment                         `which python` on Linux/macOS or
                                      `where python` on Windows.

  API is unreachable                  Run `docker compose ps` and inspect
                                      `docker compose logs -f`.

  Readiness check fails               Check provider connectivity and
                                      application logs.

  LLM request fails                   Verify endpoint, model name, API
                                      key, provider availability, and
                                      network access.

  Vector store cannot connect         Confirm its container is healthy
                                      and host/port settings are correct.

  Database connection fails           Check database service,
                                      credentials, database name, and
                                      port.

  Authentication returns 401/403      Verify the API key/token and
                                      required permissions.

  Ingestion fails                     Check source path, supported file
                                      type, permissions, and logs.
  -----------------------------------------------------------------------

## Documentation

Architecture and design documents:

-   `docs/Architecture/overview.md`
-   `docs/Architecture/system-design.md`
-   `docs/Architecture/data-flow.md`
-   `docs/Architecture/Folder Structure.md`

## Development

Run the test suite:

``` bash
pytest
```

Run a focused test directory:

``` bash
pytest Organon/tests/
```

Use the project's configured linting, formatting, and type-checking
tools where applicable.

## Security notes

-   Keep credentials in local environment files or a secrets manager.
-   Do not commit `organon.env`, tokens, or private configuration.
-   Use strong authentication and TLS in production.
-   Restrict database and vector-store network access.
-   Review tenant and document permissions before exposing the API.
-   Replace development credentials and local-only settings before
    deployment.

## Contributing

1.  Create a focused branch.
2.  Add or update tests for changed behavior.
3.  Run the relevant test suite.
4.  Update documentation when public behavior or configuration changes.
5.  Never include secrets or local environment files in a pull request.

## License

Add the project's selected license and license file here before
publishing or distributing ORGANON.
