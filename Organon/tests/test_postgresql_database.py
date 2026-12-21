
import os
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select, text

import core.metadata.providers.postgresql.database as database_module
from core.metadata.providers.postgresql.database import PostgreSQLDatabase
from core.metadata.providers.postgresql.models import DocumentORM


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgresql_database_connection():
    database_url = os.environ["ORGANON_DATABASE_URL"]
    database = PostgreSQLDatabase(database_url)

    try:
        await database.connect()
    finally:
        await database.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgresql_database_session():
    database_url = os.environ["ORGANON_DATABASE_URL"]
    database = PostgreSQLDatabase(database_url)

    try:
        async with database.session() as session:
            result = await session.execute(text("SELECT 1"))

            assert result.scalar_one() == 1

    finally:
        await database.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_postgresql_transaction_rollback():
    database_url = os.environ["ORGANON_DATABASE_URL"]
    database = PostgreSQLDatabase(database_url)

    document_id = uuid.uuid4()
    external_id = f"rollback-test-{document_id}"

    try:
        with pytest.raises(RuntimeError):
            async with database.session() as session:
                async with session.begin():
                    document = DocumentORM(
                        id=document_id,
                        tenant_id="test-tenant",
                        external_id=external_id,
                    )

                    session.add(document)

                    raise RuntimeError("Simulated failure")

        async with database.session() as session:
            result = await session.execute(
                select(DocumentORM).where(DocumentORM.id == document_id)
            )

            assert result.scalar_one_or_none() is None

    finally:
        await database.close()


@pytest.mark.parametrize("invalid_url", ["", "   ", None, 123])
def test_unit_postgresql_database_rejects_invalid_url(invalid_url):
    with pytest.raises(ValueError, match="Database URL must be a non-empty string"):
        PostgreSQLDatabase(invalid_url)


@pytest.mark.asyncio
async def test_unit_postgresql_database_lifecycle(monkeypatch):
    mock_connection = AsyncMock()
    mock_session = AsyncMock()

    @asynccontextmanager
    async def _connect_ctx():
        yield mock_connection

    @asynccontextmanager
    async def _session_ctx():
        yield mock_session

    mock_engine = MagicMock()
    mock_engine.connect = _connect_ctx
    mock_engine.dispose = AsyncMock()

    mock_create_engine = MagicMock(return_value=mock_engine)
    mock_session_factory = MagicMock(side_effect=_session_ctx)
    mock_sessionmaker = MagicMock(return_value=mock_session_factory)

    monkeypatch.setattr(database_module, "create_async_engine", mock_create_engine)
    monkeypatch.setattr(database_module, "async_sessionmaker", mock_sessionmaker)

    database = PostgreSQLDatabase("postgresql+asyncpg://user:pass@localhost:5432/organon")

    mock_create_engine.assert_called_once_with(
        "postgresql+asyncpg://user:pass@localhost:5432/organon",
        pool_pre_ping=True,
    )
    mock_sessionmaker.assert_called_once()

    await database.connect()
    mock_connection.execute.assert_awaited_once()
    executed_sql = str(mock_connection.execute.await_args.args[0])
    assert executed_sql == "SELECT 1"

    async with database.session() as yielded_session:
        assert yielded_session is mock_session

    await database.close()
    mock_engine.dispose.assert_awaited_once()
