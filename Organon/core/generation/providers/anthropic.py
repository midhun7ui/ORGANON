"""
ORGANON - Anthropic LLM Provider

Async HTTP integration with Anthropic's Messages API using httpx.
"""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from core.exceptions import ConfigurationError, GenerationError, ProviderError
from core.generation.base import (
    GenerationChunk,
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    TokenUsage,
)


class AnthropicLLMProvider(LLMProvider):
    """Async HTTP provider for Anthropic's /v1/messages API."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        base_url: str = "https://api.anthropic.com",
        timeout: float = 30.0,
        default_max_tokens: int = 1024,
        anthropic_version: str = "2023-06-01",
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ConfigurationError("Anthropic api_key must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ConfigurationError("Anthropic model must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigurationError("Anthropic base_url must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("timeout must be a positive number.")
        if (
            isinstance(default_max_tokens, bool)
            or not isinstance(default_max_tokens, int)
            or default_max_tokens <= 0
        ):
            raise ConfigurationError("default_max_tokens must be a positive integer.")
        if not isinstance(anthropic_version, str) or not anthropic_version.strip():
            raise ConfigurationError("anthropic_version must be a non-empty string.")

        self.api_key = api_key
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.default_max_tokens = default_max_tokens
        self.anthropic_version = anthropic_version
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the shared async HTTP client."""

        if self.client is not None:
            return

        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.anthropic_version,
            },
            timeout=self.timeout,
        )

    async def close(self) -> None:
        """Close the async HTTP client."""

        if self.client is None:
            return

        await self.client.aclose()
        self.client = None

    def _build_payload(self, request: GenerationRequest, *, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "system": request.system_prompt,
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "temperature": request.temperature,
            "messages": [
                {"role": "user", "content": request.build_user_prompt()},
            ],
            "stream": stream,
        }

    @staticmethod
    def _parse_usage(raw_usage: Any) -> TokenUsage:
        if not isinstance(raw_usage, dict):
            return TokenUsage()
        prompt_tokens = int(raw_usage.get("input_tokens", 0) or 0)
        completion_tokens = int(raw_usage.get("output_tokens", 0) or 0)
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    @staticmethod
    def _raise_http_error(exc: httpx.HTTPStatusError) -> None:
        status = exc.response.status_code
        detail = exc.response.text[:300]
        if status == 429:
            retry_after = exc.response.headers.get("retry-after")
            suffix = f" (retry-after={retry_after})" if retry_after else ""
            raise GenerationError(
                f"Anthropic rate limit exceeded (HTTP 429){suffix}: {detail}"
            ) from exc
        raise GenerationError(
            f"Anthropic provider returned HTTP {status}: {detail}"
        ) from exc

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Send an Anthropic Messages API request and normalize the response."""

        if self.client is None:
            raise ProviderError("AnthropicLLMProvider is not connected.")

        payload = self._build_payload(request, stream=False)

        try:
            response = await self.client.post("/v1/messages", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise GenerationError("Anthropic LLM request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            self._raise_http_error(exc)
        except httpx.HTTPError as exc:
            raise GenerationError(f"Anthropic HTTP request failed: {exc}") from exc
        except ValueError as exc:
            raise GenerationError("Anthropic provider returned invalid JSON.") from exc

        try:
            blocks = data["content"]
            if not isinstance(blocks, list) or not blocks:
                raise KeyError("content")
            text_parts = [
                block["text"]
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            if not text_parts:
                raise KeyError("text")
            content = "".join(text_parts)
        except (KeyError, TypeError) as exc:
            raise GenerationError("Malformed response from Anthropic provider.") from exc

        return GenerationResponse(
            content=content,
            model=str(data.get("model") or self.model),
            usage=self._parse_usage(data.get("usage")),
            finish_reason=data.get("stop_reason"),
            raw_metadata={"id": data.get("id")} if data.get("id") else {},
        )

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        """Stream Anthropic Messages API SSE chunks."""

        if self.client is None:
            raise ProviderError("AnthropicLLMProvider is not connected.")

        payload = self._build_payload(request, stream=True)

        try:
            async with self.client.stream("POST", "/v1/messages", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue

                    raw_data = stripped[len("data:") :].strip()
                    try:
                        event = json.loads(raw_data)
                    except ValueError as exc:
                        raise GenerationError(
                            "Invalid JSON chunk in Anthropic stream."
                        ) from exc

                    event_type = event.get("type")
                    if event_type == "content_block_delta":
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            text = delta.get("text") or ""
                            if text:
                                yield GenerationChunk(delta=text)
                    elif event_type == "message_delta":
                        delta = event.get("delta") or {}
                        stop_reason = delta.get("stop_reason")
                        usage = (
                            self._parse_usage(event.get("usage"))
                            if event.get("usage") is not None
                            else None
                        )
                        if stop_reason is not None or usage is not None:
                            yield GenerationChunk(
                                delta="",
                                finish_reason=stop_reason,
                                usage=usage,
                            )
                    elif event_type == "message_stop":
                        break
                    elif event_type == "error":
                        err = event.get("error") or {}
                        raise GenerationError(
                            f"Anthropic stream error: {err.get('message', 'unknown')}"
                        )
        except httpx.TimeoutException as exc:
            raise GenerationError("Anthropic stream timed out.") from exc
        except httpx.HTTPStatusError as exc:
            self._raise_http_error(exc)
        except httpx.HTTPError as exc:
            raise GenerationError(f"Anthropic stream failed: {exc}") from exc
