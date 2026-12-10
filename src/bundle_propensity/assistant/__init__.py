"""AI Assistant package: swappable LLM providers, read-only tools, and chat orchestrator."""

from bundle_propensity.assistant.llm_provider import (
    DeterministicFallbackProvider,
    GeminiProvider,
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_llm_provider,
)
from bundle_propensity.assistant.service import AssistantService
from bundle_propensity.assistant.tools import AssistantToolkit

__all__ = [
    "AssistantService",
    "AssistantToolkit",
    "DeterministicFallbackProvider",
    "GeminiProvider",
    "LLMProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "build_llm_provider",
]
