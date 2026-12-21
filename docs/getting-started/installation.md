# Installation

## Requirements

- Python `>=3.11`
- PostgreSQL `17` (or compatible PostgreSQL server for metadata and document versioning)
- ChromaDB `1.4.1` (default local vector store) or another supported store (`qdrant`, `pinecone`, `weaviate`, `faiss`)
- Docker and Docker Compose (optional, recommended for local stack setup)

## Option A: Local Virtual Environment

```bash
python -m venv .env
source .env/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

### Optional Extras ([pyproject.toml](../../pyproject.toml))

Install optional provider extras when enabling additional backends:

```bash
pip install -e ".[cache]"          # redis
pip install -e ".[documents]"      # pypdf, python-docx, beautifulsoup4
pip install -e ".[vectorstores]"   # qdrant-client, pinecone, weaviate-client, faiss-cpu
pip install -e ".[observability]"  # opentelemetry, langfuse, arize-phoenix-otel
pip install -e ".[dev]"            # pytest, pytest-asyncio
```

If you prefer not to run editable installation, invoke the CLI with `PYTHONPATH=Organon`:

```bash
PYTHONPATH=Organon .env/bin/python -m core --help
```

## Option B: Docker Image

Build the container image directly using [Dockerfile](../../Dockerfile) (non-root `organon` user on `python:3.12-slim` with CPU PyTorch):

```bash
docker compose --env-file organon.env build organon-api
```
