"""
ORGANON - LLM Provider Registration

Registers built-in LLM providers with the ORGANON registry.
"""

from typing import Any

from core.generation.base import LLMProvider
from core.generation.providers.anthropic import AnthropicLLMProvider
from core.generation.providers.openai_compatible import (
    MistralLLMProvider,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
)
from core.registry import Registry


def register_llm_providers(registry: Registry) -> None:
    """Register built-in LLM providers."""

    registry.register(
        category="llm",
        name="openai_compatible",
        provider=OpenAICompatibleLLMProvider,
    )
    registry.register(
        category="llm",
        name="openai",
        provider=OpenAICompatibleLLMProvider,
    )
    registry.register(
        category="llm",
        name="ollama",
        provider=OllamaLLMProvider,
    )
    registry.register(
        category="llm",
        name="mistral",
        provider=MistralLLMProvider,
    )
    registry.register(
        category="llm",
        name="anthropic",
        provider=AnthropicLLMProvider,
    )


def create_llm_provider(
    registry: Registry,
    provider: str,
    config: dict[str, Any] | None = None,
) -> LLMProvider:
    """Instantiate a registered LLM provider."""

    factory = registry.get("llm", provider)
    return factory(**(config or {}))
