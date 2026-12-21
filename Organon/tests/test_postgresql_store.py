import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import uuid

import pytest
from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError

from core.documents.models import DocumentRecord, VersionStatus
from core.exceptions import (
    DocumentAlreadyExistsError,
    DocumentNotFoundError,
    InvalidVersionStateError,
    ValidationError,
)
from core.metadata.providers.postgresql.database import PostgreSQLDatabase
from core.metadata.providers.postgresql.models import DocumentORM, DocumentVersionORM
from core.metadata.providers.postgresql.store import PostgreSQLMetadataStore


@pytest.fixture
async def metadata_store():
    # Read the database URL from the environment.
    database_url = os.environ["ORGANON_DATABASE_URL"]

    # Initialize the database and metadata store.
    database = PostgreSQLDatabase(database_url)
    store = PostgreSQLMetadataStore(database)

    # Generate unique identifiers to avoid test data conflicts.
    tenant_id = f"test-company-{uuid.uuid4()}"
    document_id = f"test-document-{uuid.uuid4()}"

    try:
        yield store, tenant_id, document_id

    finally:
        # Clean up the document created by the test.
        async with database.session() as session:
            async with session.begin():
                await session.execute(
                    delete(DocumentORM).where(
                        DocumentORM.tenant_id == tenant_id,
                        DocumentORM.external_id == document_id,
                    )
                )

        # Release database resources.
        await database.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_and_get_document(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a new document.
    document = DocumentRecord(
        id=document_id,
        tenant_id=tenant_id,
    )

    created = await store.create_document(document)

    # Verify the created document.
    assert created.id == document_id
    assert created.tenant_id == tenant_id
    assert created.current_version_id is None

    # Retrieve the document from PostgreSQL.
    retrieved = await store.get_document(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    # Verify the retrieved document.
    assert retrieved is not None
    assert retrieved.id == document_id
    assert retrieved.tenant_id == tenant_id


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_document_versions(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create the parent document first.
    document = DocumentRecord(
        id=document_id,
        tenant_id=tenant_id,
    )
    await store.create_document(document)

    # Create the first version.
    first_version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert first_version.version_number == 1
    assert first_version.status.value == "processing"

    # Create the second version.
    second_version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert second_version.version_number == 2
    assert second_version.status.value == "processing"
    assert second_version.document_id == document_id


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_version(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create a version.
    version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    # Retrieve that specific version.
    retrieved = await store.get_version(
        document_id=document_id,
        version_id=version.id,
        tenant_id=tenant_id,
    )

    assert retrieved is not None
    assert retrieved.id == version.id
    assert retrieved.document_id == document_id
    assert retrieved.version_number == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_list_versions(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create three versions.
    for _ in range(3):
        await store.create_version(
            document_id=document_id,
            tenant_id=tenant_id,
        )

    # Retrieve all versions.
    versions = await store.list_versions(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert len(versions) == 3

    # Versions should be ordered newest first.
    assert [version.version_number for version in versions] == [3, 2, 1]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mark_version_ready(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create a version in PROCESSING state.
    version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert version.status.value == "processing"

    # Mark the version as READY after processing.
    ready_version = await store.mark_version_ready(
        document_id=document_id,
        version_id=version.id,
        tenant_id=tenant_id,
    )

    assert ready_version.status.value == "ready"
    assert ready_version.id == version.id


@pytest.mark.integration
@pytest.mark.asyncio
async def test_activate_version(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create and prepare the first version.
    first_version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    await store.mark_version_ready(
        document_id=document_id,
        version_id=first_version.id,
        tenant_id=tenant_id,
    )

    # Activate the first version.
    active_version = await store.activate_version(
        document_id=document_id,
        version_id=first_version.id,
        tenant_id=tenant_id,
    )

    assert active_version.status.value == "active"

    # Verify that the document points to the active version.
    document = await store.get_document(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert document.current_version_id == first_version.id

    # Create and prepare a second version.
    second_version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    await store.mark_version_ready(
        document_id=document_id,
        version_id=second_version.id,
        tenant_id=tenant_id,
    )

    # Activate the second version.
    new_active_version = await store.activate_version(
        document_id=document_id,
        version_id=second_version.id,
        tenant_id=tenant_id,
    )

    assert new_active_version.status.value == "active"

    # Verify that the first version is now archived.
    archived_version = await store.get_version(
        document_id=document_id,
        version_id=first_version.id,
        tenant_id=tenant_id,
    )

    assert archived_version.status.value == "archived"

    # Verify that the document points to the second version.
    updated_document = await store.get_document(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert updated_document.current_version_id == second_version.id


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mark_version_failed(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create a version.
    version = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    # Mark the version as failed.
    failed_version = await store.mark_version_failed(
        document_id=document_id,
        version_id=version.id,
        tenant_id=tenant_id,
    )

    # Verify the failed state.
    assert failed_version.status.value == "failed"

    # Confirm that the document has no active version.
    document = await store.get_document(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    assert document.current_version_id is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_version_creation(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create the parent document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create 10 versions concurrently.
    versions = await asyncio.gather(
        *[
            store.create_version(
                document_id=document_id,
                tenant_id=tenant_id,
            )
            for _ in range(10)
        ]
    )

    # Extract and sort the generated version numbers.
    version_numbers = sorted(version.version_number for version in versions)

    # Every version number must be unique and sequential.
    assert version_numbers == list(range(1, 11))

    # Every version must have a unique ID.
    version_ids = [version.id for version in versions]
    assert len(set(version_ids)) == 10


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_version_activation(metadata_store):
    store, tenant_id, document_id = metadata_store

    # Create a document.
    await store.create_document(DocumentRecord(id=document_id, tenant_id=tenant_id))

    # Create two versions.
    version_1 = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    version_2 = await store.create_version(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    # Both versions must be READY before activation.
    await store.mark_version_ready(
        document_id=document_id,
        version_id=version_1.id,
        tenant_id=tenant_id,
    )

    await store.mark_version_ready(
        document_id=document_id,
        version_id=version_2.id,
        tenant_id=tenant_id,
    )

    # Attempt to activate both versions concurrently.
    results = await asyncio.gather(
        store.activate_version(
            document_id=document_id,
            version_id=version_1.id,
            tenant_id=tenant_id,
        ),
        store.activate_version(
            document_id=document_id,
            version_id=version_2.id,
            tenant_id=tenant_id,
        ),
    )

    # Both activation operations should complete.
    assert len(results) == 2

    # Retrieve the final document and its versions.
    document = await store.get_document(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    versions = await store.list_versions(
        document_id=document_id,
        tenant_id=tenant_id,
    )

    active_versions = [
        version for version in versions if version.status == VersionStatus.ACTIVE
    ]

    # Exactly one version must remain ACTIVE.
    assert len(active_versions) == 1

    # The document pointer must reference that active version.
    assert document.current_version_id == active_versions[0].id


def _build_mock_database(execute_results: list | None = None, flush_side_effect=None):
    """Build a mocked PostgreSQLDatabase with queued session.execute() results."""
    queued = list(execute_results or [])
    session = MagicMock()
    session.added = []

    @asynccontextmanager
    async def _begin():
        yield

    def _add(obj):
        session.added.append(obj)

    async def _flush():
        if flush_side_effect is not None:
            raise flush_side_effect

    async def _refresh(obj):
        now = datetime.now(timezone.utc)
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        if getattr(obj, "created_at", None) is None:
            obj.created_at = now
        if isinstance(obj, DocumentORM) and getattr(obj, "updated_at", None) is None:
            obj.updated_at = now

    async def _execute(_statement):
        if not queued:
            raise AssertionError("Unexpected session.execute() call in unit test.")
        return queued.pop(0)

    session.begin = _begin
    session.add = MagicMock(side_effect=_add)
    session.flush = AsyncMock(side_effect=_flush)
    session.refresh = AsyncMock(side_effect=_refresh)
    session.execute = AsyncMock(side_effect=_execute)

    database = MagicMock(spec=PostgreSQLDatabase)
    database.connect = AsyncMock()
    database.close = AsyncMock()

    @asynccontextmanager
    async def _session_ctx():
        yield session

    database.session = _session_ctx
    return database, session


def _scalar_result(value):
    result = MagicMock()
    result.scalar_one.return_value = value
    result.scalar_one_or_none.return_value = value
    return result


@pytest.mark.asyncio
async def test_unit_store_connect_and_close():
    database, _ = _build_mock_database()
    store = PostgreSQLMetadataStore(database)

    await store.connect()
    await store.close()

    database.connect.assert_awaited_once()
    database.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_unit_create_and_get_document():
    now = datetime.now(timezone.utc)
    doc_orm = DocumentORM(
        id=uuid.uuid4(),
        tenant_id="tenant-1",
        external_id="doc-1",
        current_version_id=None,
        created_at=now,
        updated_at=now,
    )
    database, session = _build_mock_database(
        execute_results=[_scalar_result(doc_orm), _scalar_result(None)]
    )
    store = PostgreSQLMetadataStore(database)

    created = await store.create_document(
        DocumentRecord(id="doc-1", tenant_id="tenant-1")
    )
    assert created.id == "doc-1"
    assert created.tenant_id == "tenant-1"
    assert created.current_version_id is None
    assert len(session.added) == 1

    retrieved = await store.get_document("doc-1", tenant_id="tenant-1")
    assert retrieved is not None
    assert retrieved.id == "doc-1"

    missing = await store.get_document("missing", tenant_id="tenant-1")
    assert missing is None


@pytest.mark.asyncio
async def test_unit_create_document_integrity_error_translation():
    dup_exc = IntegrityError(
        "INSERT",
        {},
        SimpleNamespace(constraint_name="uq_documents_tenant_external_id"),
    )
    database_dup, _ = _build_mock_database(flush_side_effect=dup_exc)
    store_dup = PostgreSQLMetadataStore(database_dup)

    with pytest.raises(DocumentAlreadyExistsError):
        await store_dup.create_document(
            DocumentRecord(id="doc-1", tenant_id="tenant-1")
        )

    other_exc = IntegrityError(
        "INSERT",
        {},
        SimpleNamespace(constraint_name="some_other_constraint"),
    )
    database_other, _ = _build_mock_database(flush_side_effect=other_exc)
    store_other = PostgreSQLMetadataStore(database_other)

    with pytest.raises(IntegrityError):
        await store_other.create_document(
            DocumentRecord(id="doc-1", tenant_id="tenant-1")
        )


@pytest.mark.asyncio
async def test_unit_create_version_increments_and_requires_document():
    doc_orm = DocumentORM(id=uuid.uuid4(), tenant_id="tenant-1", external_id="doc-1")
    database, _ = _build_mock_database(
        execute_results=[
            _scalar_result(doc_orm),
            _scalar_result(2),
            _scalar_result(None),
        ]
    )
    store = PostgreSQLMetadataStore(database)

    version = await store.create_version("doc-1", tenant_id="tenant-1")
    assert version.document_id == "doc-1"
    assert version.version_number == 3
    assert version.status == VersionStatus.PROCESSING

    with pytest.raises(DocumentNotFoundError):
        await store.create_version("missing-doc", tenant_id="tenant-1")


@pytest.mark.asyncio
async def test_unit_get_and_list_versions_validation_and_mapping():
    now = datetime.now(timezone.utc)
    version_id = uuid.uuid4()
    version_orm = DocumentVersionORM(
        id=version_id,
        document_id=uuid.uuid4(),
        version_number=2,
        status=VersionStatus.READY.value,
        created_at=now,
    )
    one_row_result = MagicMock()
    one_row_result.one_or_none.return_value = (version_orm, "doc-1")

    list_rows_result = MagicMock()
    list_rows_result.all.return_value = [(version_orm, "doc-1")]

    database, _ = _build_mock_database(
        execute_results=[one_row_result, list_rows_result]
    )
    store = PostgreSQLMetadataStore(database)

    with pytest.raises(ValidationError):
        await store.get_version("doc-1", "not-a-uuid", tenant_id="tenant-1")

    fetched = await store.get_version("doc-1", str(version_id), tenant_id="tenant-1")
    assert fetched is not None
    assert fetched.id == str(version_id)
    assert fetched.status == VersionStatus.READY

    for invalid_limit in (0, -5, True):
        with pytest.raises(ValidationError):
            await store.list_versions("doc-1", tenant_id="tenant-1", limit=invalid_limit)

    for invalid_cursor in (0, -1, False):
        with pytest.raises(ValidationError):
            await store.list_versions(
                "doc-1",
                tenant_id="tenant-1",
                before_version_number=invalid_cursor,
            )

    listed = await store.list_versions("doc-1", tenant_id="tenant-1", limit=10)
    assert len(listed) == 1
    assert listed[0].version_number == 2


@pytest.mark.asyncio
async def test_unit_version_lifecycle_transitions_and_activation():
    doc_id = uuid.uuid4()
    prev_ver_id = uuid.uuid4()
    new_ver_id = uuid.uuid4()
    doc_orm = DocumentORM(
        id=doc_id,
        tenant_id="tenant-1",
        external_id="doc-1",
        current_version_id=prev_ver_id,
    )
    prev_ver = DocumentVersionORM(
        id=prev_ver_id,
        document_id=doc_id,
        version_number=1,
        status=VersionStatus.ACTIVE.value,
    )
    new_ver = DocumentVersionORM(
        id=new_ver_id,
        document_id=doc_id,
        version_number=2,
        status=VersionStatus.PROCESSING.value,
    )

    database, _ = _build_mock_database(
        execute_results=[
            # mark_version_ready
            _scalar_result(doc_orm),
            _scalar_result(new_ver),
            # activate_version
            _scalar_result(doc_orm),
            _scalar_result(new_ver),
            _scalar_result(prev_ver),
            # mark_version_failed on already-ACTIVE version -> InvalidVersionStateError
            _scalar_result(doc_orm),
            _scalar_result(new_ver),
            # mark_version_ready on missing version -> DocumentNotFoundError
            _scalar_result(doc_orm),
            _scalar_result(None),
        ]
    )
    store = PostgreSQLMetadataStore(database)

    ready = await store.mark_version_ready(
        "doc-1", str(new_ver_id), tenant_id="tenant-1"
    )
    assert ready.status == VersionStatus.READY

    activated = await store.activate_version(
        "doc-1", str(new_ver_id), tenant_id="tenant-1"
    )
    assert activated.status == VersionStatus.ACTIVE
    assert activated.activated_at is not None
    assert prev_ver.status == VersionStatus.ARCHIVED.value
    assert doc_orm.current_version_id == new_ver_id

    with pytest.raises(InvalidVersionStateError):
        await store.mark_version_failed(
            "doc-1", str(new_ver_id), tenant_id="tenant-1"
        )

    with pytest.raises(DocumentNotFoundError):
        await store.mark_version_ready(
            "doc-1", str(uuid.uuid4()), tenant_id="tenant-1"
        )

