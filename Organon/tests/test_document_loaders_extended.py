import types
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from core.documents.loaders.docx import DocxLoader
from core.documents.loaders.markdown import MarkdownLoader
from core.documents.loaders.pdf import PDFLoader
from core.documents.loaders.web import WebPageLoader
from core.documents.registration import (
    register_document_loaders,
    resolve_loader_name,
)
from core.exceptions import ConfigurationError, IngestionError, SecurityError
from core.registry import Registry


@pytest.mark.asyncio
async def test_markdown_loader_extracts_frontmatter_and_body(tmp_path):
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "---\ntitle: Organon Guide\nauthor: Midhun\nversion: 2\n---\n\n# Ignored Heading\n\nBody content here.\n",
        encoding="utf-8",
    )

    loader = MarkdownLoader()
    docs = await loader.load(md_file)

    assert len(docs) == 1
    assert "Body content here." in docs[0].content
    assert docs[0].metadata["title"] == "Organon Guide"
    assert docs[0].metadata["author"] == "Midhun"
    assert docs[0].metadata["version"] == 2
    assert docs[0].metadata["file_type"] == "markdown"


@pytest.mark.asyncio
async def test_markdown_loader_extracts_h1_title_when_no_frontmatter(tmp_path):
    md_file = tmp_path / "notes.markdown"
    md_file.write_text("# Quickstart\n\nInstall dependencies.\n", encoding="utf-8")

    docs = await MarkdownLoader().load(md_file)

    assert len(docs) == 1
    assert docs[0].metadata["title"] == "Quickstart"


@pytest.mark.asyncio
async def test_markdown_loader_rejects_empty_body(tmp_path):
    md_file = tmp_path / "empty.md"
    md_file.write_text("---\ntitle: Empty\n---\n   \n", encoding="utf-8")

    with pytest.raises(IngestionError, match="empty"):
        await MarkdownLoader().load(md_file)


@pytest.mark.asyncio
async def test_web_loader_blocks_private_and_loopback_ips():
    loader = WebPageLoader()

    with pytest.raises(SecurityError, match="blocked"):
        await loader.load("http://127.0.0.1:8000/secret")

    with pytest.raises(SecurityError, match="blocked"):
        await loader.load("http://10.0.0.1/admin")


@pytest.mark.asyncio
async def test_web_loader_blocks_dns_resolving_to_private_ip(monkeypatch):
    monkeypatch.setattr(
        "core.documents.loaders.web.socket.getaddrinfo",
        lambda *args, **kwargs: [(2, 1, 6, "", ("192.168.1.50", 80))],
    )

    loader = WebPageLoader()
    with pytest.raises(SecurityError, match="blocked address"):
        await loader.load("https://internal.example.com/docs")


@pytest.mark.asyncio
async def test_web_loader_extracts_visible_text_and_title(monkeypatch):
    monkeypatch.setattr(
        "core.documents.loaders.web.socket.getaddrinfo",
        lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 443))],
    )

    html = (
        "<html><head><title>ORGANON Docs</title>"
        "<style>body{color:red}</style></head>"
        "<body><h1>Welcome</h1><p>Modular RAG.</p>"
        "<script>alert(1)</script></body></html>"
    )
    fake_response = httpx.Response(
        status_code=200,
        content=html.encode("utf-8"),
        request=httpx.Request("GET", "https://example.com/docs"),
    )

    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "core.documents.loaders.web.httpx.AsyncClient",
        lambda **kwargs: mock_client,
    )

    docs = await WebPageLoader().load("https://example.com/docs")

    assert len(docs) == 1
    assert "Welcome" in docs[0].content
    assert "Modular RAG." in docs[0].content
    assert "alert(1)" not in docs[0].content
    assert "color:red" not in docs[0].content
    assert docs[0].metadata["title"] == "ORGANON Docs"
    assert docs[0].metadata["file_type"] == "html"


@pytest.mark.asyncio
async def test_pdf_loader_with_mocked_pypdf_and_missing_dep(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    fake_page = MagicMock()
    fake_page.extract_text.return_value = "Extracted PDF page."
    fake_reader = MagicMock()
    fake_reader.pages = [fake_page]
    fake_pypdf = types.SimpleNamespace(PdfReader=MagicMock(return_value=fake_reader))

    monkeypatch.setattr(PDFLoader, "_import_pypdf", staticmethod(lambda: fake_pypdf))
    docs = await PDFLoader().load(pdf_file)

    assert len(docs) == 1
    assert docs[0].content == "Extracted PDF page."
    assert docs[0].metadata["page_count"] == 1
    assert docs[0].metadata["file_type"] == "pdf"

    monkeypatch.setattr(
        PDFLoader,
        "_import_pypdf",
        staticmethod(lambda: (_ for _ in ()).throw(ConfigurationError("Optional dependency 'pypdf' is required"))),
    )
    with pytest.raises(ConfigurationError, match="pypdf"):
        await PDFLoader().load(pdf_file)


@pytest.mark.asyncio
async def test_docx_loader_with_mocked_python_docx_and_missing_dep(tmp_path, monkeypatch):
    docx_file = tmp_path / "sample.docx"
    docx_file.write_bytes(b"PK\x03\x04dummy")

    para = types.SimpleNamespace(text="First paragraph.")
    row = types.SimpleNamespace(cells=[types.SimpleNamespace(text="Col A"), types.SimpleNamespace(text="Col B")])
    table = types.SimpleNamespace(rows=[row])
    fake_doc = types.SimpleNamespace(paragraphs=[para], tables=[table])
    fake_docx = types.SimpleNamespace(Document=MagicMock(return_value=fake_doc))

    monkeypatch.setattr(DocxLoader, "_import_docx", staticmethod(lambda: fake_docx))
    docs = await DocxLoader().load(docx_file)

    assert len(docs) == 1
    assert "First paragraph." in docs[0].content
    assert "Col A | Col B" in docs[0].content
    assert docs[0].metadata["file_type"] == "docx"

    monkeypatch.setattr(
        DocxLoader,
        "_import_docx",
        staticmethod(lambda: (_ for _ in ()).throw(ConfigurationError("Optional dependency 'python-docx' is required"))),
    )
    with pytest.raises(ConfigurationError, match="python-docx"):
        await DocxLoader().load(docx_file)


def test_loader_registration_and_source_routing():
    registry = Registry()
    register_document_loaders(registry)

    registered = set(registry.list_providers("document_loader"))
    assert {"text", "markdown", "web", "pdf", "docx"}.issubset(registered)

    assert resolve_loader_name("doc.txt") == "text"
    assert resolve_loader_name("readme.MD") == "markdown"
    assert resolve_loader_name("spec.pdf") == "pdf"
    assert resolve_loader_name("notes.docx") == "docx"
    assert resolve_loader_name("https://example.com/page") == "web"

    with pytest.raises(IngestionError):
        resolve_loader_name("archive.zip")
