"""
ORGANON - OpenAI-Compatible LLM Provider

Supports OpenAI, Ollama, vLLM, and other OpenAI-compatible chat completion APIs.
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


class OpenAICompatibleLLMProvider(LLMProvider):
    """Async HTTP provider for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 30.0,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ConfigurationError("LLM model must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigurationError("base_url must be a non-empty string.")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigurationError("api_key must be a non-empty string when provided.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigurationError("timeout must be a positive number.")
        if default_headers is not None and not isinstance(default_headers, dict):
            raise ConfigurationError("default_headers must be a dictionary or None.")

        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.default_headers = dict(default_headers) if default_headers else {}
        self.client: httpx.AsyncClient | None = None

    async def connect(self) -> None:
        """Initialize the shared async HTTP client."""

        if self.client is not None:
            return

        headers = {
            "Content-Type": "application/json",
            **self.default_headers,
        }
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

    def _build_payload(self, request: GenerationRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.build_user_prompt()},
            ],
            "temperature": request.temperature,
            "stream": stream,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    @staticmethod
    def _parse_usage(raw_usage: Any) -> TokenUsage:
        if not isinstance(raw_usage, dict):
            return TokenUsage()
        return TokenUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )

    @staticmethod
    def _raise_http_error(exc: httpx.HTTPStatusError) -> None:
        status = exc.response.status_code
        detail = exc.response.text[:300]
        if status == 429:
            raise GenerationError(
                f"OpenAI-compatible provider rate limit exceeded (HTTP 429): {detail}"
            ) from exc
        raise GenerationError(
            f"OpenAI-compatible provider returned HTTP {status}: {detail}"
        ) from exc

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Send a chat completion request and normalize the response."""

        if self.client is None:
            raise ProviderError("OpenAICompatibleLLMProvider is not connected.")

        payload = self._build_payload(request, stream=False)

        try:
            response = await self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise GenerationError("OpenAI-compatible LLM request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            self._raise_http_error(exc)
        except httpx.HTTPError as exc:
            raise GenerationError(f"OpenAI-compatible HTTP request failed: {exc}") from exc
        except ValueError as exc:
            raise GenerationError("OpenAI-compatible provider returned invalid JSON.") from exc

        try:
            choices = data["choices"]
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            first_choice = choices[0]
            content = first_choice["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(
                "Malformed response from OpenAI-compatible provider."
            ) from exc

        return GenerationResponse(
            content=content,
            model=str(data.get("model") or self.model),
            usage=self._parse_usage(data.get("usage")),
            finish_reason=first_choice.get("finish_reason"),
            raw_metadata={"id": data.get("id")} if data.get("id") else {},
        )

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        """Stream chat completion chunks over SSE."""

        if self.client is None:
            raise ProviderError("OpenAICompatibleLLMProvider is not connected.")

        payload = self._build_payload(request, stream=True)

        try:
            async with self.client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    raw_data = stripped[len("data:") :].strip()
                    if raw_data == "[DONE]":
                        break

                    try:
                        event = json.loads(raw_data)
                    except ValueError as exc:
                        raise GenerationError(
                            "Invalid JSON chunk in OpenAI-compatible stream."
                        ) from exc

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text_delta = delta.get("content") or ""
                    finish_reason = choices[0].get("finish_reason")
                    usage = (
                        self._parse_usage(event.get("usage"))
                        if event.get("usage") is not None
                        else None
                    )
                    if text_delta or finish_reason is not None or usage is not None:
                        yield GenerationChunk(
                            delta=text_delta,
                            finish_reason=finish_reason,
                            usage=usage,
                        )
        except httpx.TimeoutException as exc:
            raise GenerationError("OpenAI-compatible stream timed out.") from exc
        except httpx.HTTPStatusError as exc:
            self._raise_http_error(exc)
        except httpx.HTTPError as exc:
            raise GenerationError(f"OpenAI-compatible stream failed: {exc}") from exc


class OllamaLLMProvider(OpenAICompatibleLLMProvider):
    """Preset OpenAI-compatible provider configured for local Ollama (Llama, Mistral, etc.)."""

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 60.0,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            default_headers=default_headers,
        )


class MistralLLMProvider(OpenAICompatibleLLMProvider):
    """Preset OpenAI-compatible provider configured for Mistral AI chat completions."""

    def __init__(
        self,
        api_key: str,
        model: str = "mistral-small-latest",
        base_url: str = "https://api.mistral.ai/v1",
        timeout: float = 30.0,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ConfigurationError("Mistral api_key must be a non-empty string.")
        super().__init__(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            default_headers=default_headers,
        )
