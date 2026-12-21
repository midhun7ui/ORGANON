"""
ORGANON - Web Page Document Loader

Fetches and extracts readable text from HTTP/HTTPS web pages with SSRF guards.
"""

import asyncio
import ipaddress
import socket
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from core.documents.base import Document, DocumentLoader
from core.exceptions import ConfigurationError, IngestionError, SecurityError


class _HTMLTextExtractor(HTMLParser):
    """Extract visible text and title from HTML markup."""

    _IGNORED_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in self._IGNORED_TAGS:
            self._ignore_depth += 1
        elif lower == "title" and self._ignore_depth == 0:
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._IGNORED_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
        elif lower == "title":
            self._in_title = False
        elif lower in {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6"}:
            if self._ignore_depth == 0:
                self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.text_parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)

    def get_title(self) -> str | None:
        title = " ".join("".join(self.title_parts).split())
        return title or None


class WebPageLoader(DocumentLoader):
    """Load HTML web pages from HTTP/HTTPS URLs into ORGANON documents."""

    def __init__(
        self,
        timeout: float = 10.0,
        max_bytes: int = 2_000_000,
        allow_private_networks: bool = False,
        user_agent: str = "ORGANON-Ingestion/1.0",
    ) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("WebPageLoader timeout must be a positive number.")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ConfigurationError("WebPageLoader max_bytes must be a positive integer.")
        if not isinstance(allow_private_networks, bool):
            raise ConfigurationError("allow_private_networks must be a boolean.")
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ConfigurationError("user_agent must be a non-empty string.")

        self.timeout = float(timeout)
        self.max_bytes = max_bytes
        self.allow_private_networks = allow_private_networks
        self.user_agent = user_agent

    @staticmethod
    def _is_disallowed_ip(ip_str: str) -> bool:
        """Return True when an IP address points to a private or local network."""

        address = ipaddress.ip_address(ip_str)
        return (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
        )

    async def _validate_url(self, url: str) -> None:
        """Validate URL scheme, host, and SSRF restrictions."""

        parsed = urlparse(url)

        if parsed.scheme.lower() not in {"http", "https"}:
            raise IngestionError(f"Unsupported URL scheme: {parsed.scheme}")

        hostname = parsed.hostname
        if not hostname:
            raise IngestionError("URL must include a valid hostname.")

        if self.allow_private_networks:
            return

        # Fast-path literal IP addresses.
        try:
            if self._is_disallowed_ip(hostname):
                raise SecurityError(
                    f"Access to private or local IP '{hostname}' is blocked."
                )
            return
        except ValueError:
            pass

        # Resolve DNS and verify every resolved IP.
        try:
            port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
            addr_info = await asyncio.to_thread(
                socket.getaddrinfo,
                hostname,
                port,
                type=socket.SOCK_STREAM,
            )
        except OSError as exc:
            raise IngestionError(f"Failed to resolve host '{hostname}': {exc}") from exc

        for _, _, _, _, sockaddr in addr_info:
            ip_str = sockaddr[0]
            if self._is_disallowed_ip(ip_str):
                raise SecurityError(
                    f"Host '{hostname}' resolves to blocked address '{ip_str}'."
                )

    async def load(self, source: str | Path) -> list[Document]:
        """Fetch a web page and extract its text content."""

        url = str(source).strip()
        if not url:
            raise IngestionError("URL source must be non-empty.")

        await self._validate_url(url)

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=False,
                headers={"User-Agent": self.user_agent},
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise IngestionError(f"Failed to fetch URL '{url}': {exc}") from exc

        if len(response.content) > self.max_bytes:
            raise IngestionError(
                f"Web page exceeds maximum allowed size ({self.max_bytes} bytes)."
            )

        extractor = _HTMLTextExtractor()
        extractor.feed(response.text)
        extractor.close()

        text = extractor.get_text()
        if not text.strip():
            raise IngestionError(f"Web page contained no readable text: {url}")

        metadata: dict[str, Any] = {
            "source": url,
            "file_type": "html",
        }
        title = extractor.get_title()
        if title:
            metadata["title"] = title

        return [Document(content=text, metadata=metadata)]
