import json

import httpx
import pytest

from core.exceptions import ConfigurationError, GenerationError, ProviderError
from core.generation.base import GenerationRequest
from core.generation.output_validator import OutputValidator
from core.generation.providers.anthropic import AnthropicLLMProvider
from core.generation.providers.openai_compatible import OpenAICompatibleLLMProvider
from core.generation.registration import create_llm_provider, register_llm_providers
from core.registry import Registry
from core.retrieval.models import BuiltContext, Citation


@pytest.mark.asyncio
async def test_openai_compatible_provider_openai_and_local_ollama_vllm():
    captured_requests = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        assert body["messages"][0]["role"] == "system"
        assert "Retrieved Context:" in body["messages"][1]["content"]
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-1",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Grounded answer [1]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 12,
                    "total_tokens": 112,
                },
            },
        )

    transport = httpx.MockTransport(handler)

    # OpenAI configuration
    provider = OpenAICompatibleLLMProvider(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        api_key="test-openai-key",
        timeout=15.0,
    )
    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        headers=provider.client.headers,
        transport=transport,
    )

    resp = await provider.generate(
        GenerationRequest(query="What is ORGANON?", context="[1] Modular RAG.")
    )
    assert resp.content == "Grounded answer [1]."
    assert resp.model == "gpt-4o-mini"
    assert resp.usage.total_tokens == 112
    assert resp.finish_reason == "stop"
    assert captured_requests[0].headers["authorization"] == "Bearer test-openai-key"
    await provider.close()

    # Local Ollama / vLLM configuration (custom base_url, no api_key)
    local_provider = OpenAICompatibleLLMProvider(
        model="llama3.1:8b",
        base_url="http://localhost:11434/v1",
        api_key=None,
        timeout=60.0,
    )
    await local_provider.connect()
    local_provider.client = httpx.AsyncClient(
        base_url=local_provider.base_url,
        headers=local_provider.client.headers,
        transport=transport,
    )

    local_resp = await local_provider.generate(
        GenerationRequest(query="Explain RAG", context="[1] Retrieval + Generation.")
    )
    assert local_resp.model == "llama3.1:8b"
    assert "authorization" not in captured_requests[1].headers
    assert str(captured_requests[1].url) == "http://localhost:11434/v1/chat/completions"
    await local_provider.close()


@pytest.mark.asyncio
async def test_openai_compatible_provider_streaming_errors_and_timeouts():
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world [1]."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}\n\n'
        "data: [DONE]\n\n"
    )

    async def stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            content=sse_body.encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )

    provider = OpenAICompatibleLLMProvider(model="vllm-model", base_url="http://localhost:8001/v1")
    with pytest.raises(ProviderError):
        await provider.generate(GenerationRequest(query="hi", context="ctx"))

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        transport=httpx.MockTransport(stream_handler),
    )
    chunks = [c async for c in provider.stream(GenerationRequest(query="hi", context="ctx"))]
    assert "".join(c.delta for c in chunks) == "Hello world [1]."
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage.total_tokens == 14
    await provider.close()

    # Timeout and HTTP error handling
    async def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(GenerationError, match="timed out"):
        await provider.generate(GenerationRequest(query="hi", context="ctx"))
    await provider.close()

    async def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=429, text="rate limit")

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        transport=httpx.MockTransport(rate_limit_handler),
    )
    with pytest.raises(GenerationError, match="429"):
        await provider.generate(GenerationRequest(query="hi", context="ctx"))
    await provider.close()


@pytest.mark.asyncio
async def test_anthropic_provider_generate_stream_and_error_handling():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "anth-test-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content.decode("utf-8"))
        assert body["max_tokens"] == 512
        assert body["system"]
        return httpx.Response(
            status_code=200,
            json={
                "id": "msg_1",
                "model": body["model"],
                "content": [{"type": "text", "text": "Anthropic grounded answer [1]."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 50, "output_tokens": 8},
            },
        )

    provider = AnthropicLLMProvider(
        api_key="anth-test-key",
        model="claude-3-5-sonnet-latest",
        default_max_tokens=512,
    )
    with pytest.raises(ProviderError):
        await provider.generate(GenerationRequest(query="q", context="c"))

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        headers=provider.client.headers,
        transport=httpx.MockTransport(handler),
    )
    resp = await provider.generate(GenerationRequest(query="q", context="c"))
    assert resp.content == "Anthropic grounded answer [1]."
    assert resp.usage.prompt_tokens == 50
    assert resp.usage.completion_tokens == 8
    assert resp.usage.total_tokens == 58
    assert resp.finish_reason == "end_turn"
    await provider.close()

    # Streaming SSE
    sse = (
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Chunk 1 "}}\n\n'
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Chunk 2"}}\n\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":10,"output_tokens":5}}\n\n'
        'data: {"type":"message_stop"}\n\n'
    )

    async def stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, content=sse.encode("utf-8"))

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        headers=provider.client.headers,
        transport=httpx.MockTransport(stream_handler),
    )
    chunks = [c async for c in provider.stream(GenerationRequest(query="q", context="c"))]
    assert "".join(c.delta for c in chunks) == "Chunk 1 Chunk 2"
    assert chunks[-1].finish_reason == "end_turn"
    await provider.close()

    # 429 rate limit with retry-after and timeout
    async def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=429,
            headers={"retry-after": "5"},
            text="Too many requests",
        )

    await provider.connect()
    provider.client = httpx.AsyncClient(
        base_url=provider.base_url,
        headers=provider.client.headers,
        transport=httpx.MockTransport(rate_limit_handler),
    )
    with pytest.raises(GenerationError, match="retry-after=5"):
        await provider.generate(GenerationRequest(query="q", context="c"))
    await provider.close()


def test_output_validator_and_llm_registration():
    ctx = BuiltContext(
        context_text="[1] Info",
        citations=[Citation(index=1, document_id="doc-1", score=0.9)],
        used_results=[],
        sufficient_context=True,
        top_score=0.9,
    )
    validator = OutputValidator()
    res = validator.validate(
        "Answer [1] and bogus [99]. Contact test@example.com.",
        ctx,
    )

    assert "[1]" in res.answer
    assert "[99]" not in res.answer
    assert "test@example.com" not in res.answer
    assert "[REDACTED_EMAIL]" in res.answer
    assert len(res.citations) == 1
    assert len(res.warnings) == 2

    registry = Registry()
    register_llm_providers(registry)
    assert set(registry.list_providers("llm")) == {
        "openai_compatible",
        "openai",
        "ollama",
        "mistral",
        "anthropic",
    }
    created = create_llm_provider(
        registry,
        "openai_compatible",
        {"model": "llama3.1", "base_url": "http://localhost:11434/v1"},
    )
    assert isinstance(created, OpenAICompatibleLLMProvider)

    with pytest.raises(ConfigurationError):
        AnthropicLLMProvider(api_key="", model="claude")
