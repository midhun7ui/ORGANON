"""
ORGANON - OpenAI-Compatible Embedding Provider

Supports OpenAI, Ollama, vLLM, and OpenAI-compatible /embeddings endpoints.
"""

from typing import Any

import httpx

from core.embeddings.base import EmbeddingProvider
from core.exceptions import ConfigurationError, ProviderError


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Async HTTP embedding provider for OpenAI-compatible /embeddings APIs."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 30.0,
        dimensions: int | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ConfigurationError("Embedding model_name must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigurationError("Embedding base_url must be a non-empty string.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("Embedding api_key must be a non-empty string or None.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("Embedding timeout must be a positive number.")
        if dimensions is not None and (
            isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0
        ):
            raise ConfigurationError("Embedding dimensions must be a positive integer.")

        self.model_name = model_name.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.dimensions = dimensions
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the shared async HTTP client."""

        if self.client is not None:
            return

        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout,
        )

    async def close(self) -> None:
        """Close the async HTTP client."""

        if self.client is None:
            return

        await self.client.aclose()
        self.client = None

    async def _request_embeddings(self, inputs: list[str]) -> list[list[float]]:
        if self.client is None:
            raise ProviderError("OpenAICompatibleEmbeddingProvider is not connected.")

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": inputs,
        }
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions

        try:
            response = await self.client.post("/embeddings", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderError("Embedding provider request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Embedding provider returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Embedding HTTP request failed: {exc}") from exc
        except ValueError as exc:
            raise ProviderError("Embedding provider returned invalid JSON.") from exc

        try:
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            vectors = [[float(v) for v in item["embedding"]] for item in items]
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Malformed embedding response payload.") from exc

        if len(vectors) != len(inputs):
            raise ProviderError(
                "Embedding provider returned an unexpected number of vectors."
            )

        return vectors

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple documents."""

        if not texts:
            return []
        return await self._request_embeddings(texts)

    async def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single query."""

        vectors = await self._request_embeddings([text])
        return vectors[0]
