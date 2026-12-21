# Contributing to ORGANON

Thank you for contributing to ORGANON!

## Repository Layout

- `Organon/core/` — Framework source package (`core.*`)
- `Organon/tests/` — Unit and live integration test suites
- `Organon/migrations/` — Alembic PostgreSQL metadata migrations
- `docs/` — Architecture, guides, security, deployment, and API documentation
- `scripts/` — Container and operational entrypoint scripts

## Development Setup

```bash
python -m venv .env
source .env/bin/activate
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e ".[dev]"
```

Or run directly with `PYTHONPATH=Organon`.

## Running Tests Before Submitting a PR

1. **Offline unit tests:**
   ```bash
   .env/bin/pytest -m "not integration" --ignore=Organon/tests/test_sentence_transformers.py -q
   ```
2. **Offline embedding tests** (with cached local HuggingFace model):
   ```bash
   HF_HUB_OFFLINE=1 .env/bin/pytest Organon/tests/test_sentence_transformers.py -q
   ```
3. **Live integration tests** (requires `postgres` + `chroma` running and `organon.env` configured):
   ```bash
   docker compose --env-file organon.env up -d --wait postgres chroma
   PYTHONPATH=Organon .env/bin/python -m core migrate
   .env/bin/pytest -m integration -v
   ```

## Coding & Architectural Guidelines

- Keep provider implementations isolated behind abstract interfaces in `base.py` and register them through `registration.py`.
- Preserve fail-closed security invariants: never introduce flags that silently disable authentication, resource ACL checks, or tenant scoping.
- Keep functions modular with clear type hints, docstrings, and unit tests covering both happy-path and failure/boundary behavior.
- Never commit `organon.env`, `.env`, local database credentials, or real API keys.
- Run the relevant unit and integration suites after your final edit before opening a pull request.

See [docs/development/provider-development.md](docs/development/provider-development.md) for adding new providers without modifying core engine logic.
