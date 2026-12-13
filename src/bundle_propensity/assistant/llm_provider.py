"""Swappable LLM provider adapters with safe fallback when no key is configured."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import requests

from bundle_propensity.config import Settings

logger = logging.getLogger("bundle_propensity.assistant")


class LLMProvider(ABC):
    """Minimal interface for swappable text-generation providers."""

    provider_name: str

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        """Return generated text, or None to use deterministic grounded formatting."""


class DeterministicFallbackProvider(LLMProvider):
    """Used when no external LLM provider or API key is configured."""

    provider_name = "deterministic_fallback"

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        return None


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI or OpenAI-compatible chat completions provider."""

    def __init__(
        self, *, api_key: str, model: str, base_url: str = "", provider_name: str = "openai"
    ):
        self.api_key = api_key
        self.model = model or "gpt-4o-mini"
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.provider_name = provider_name

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.api_key:
            return None
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=25,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            logger.warning(
                "LLM provider '%s' failed; using grounded fallback (%s)",
                self.provider_name,
                type(exc).__name__,
            )
            return None


class GeminiProvider(LLMProvider):
    """Google Gemini REST generateContent provider."""

    provider_name = "gemini"

    def __init__(self, *, api_key: str, model: str):
        self.api_key = api_key
        self.model = model or "gemini-2.0-flash"

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.api_key:
            return None
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            response = requests.post(
                url,
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.2},
                },
                timeout=25,
            )
            response.raise_for_status()
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            logger.warning(
                "LLM provider 'gemini' failed; using grounded fallback (%s)", type(exc).__name__
            )
            return None


class OllamaProvider(LLMProvider):
    """Local Ollama chat provider (no API key required)."""

    provider_name = "ollama"

    def __init__(self, *, model: str, base_url: str = ""):
        self.model = model or "llama3.2"
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=25,
            )
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"].strip()
        except Exception as exc:
            logger.warning(
                "LLM provider 'ollama' failed; using grounded fallback (%s)", type(exc).__name__
            )
            return None


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider or safe fallback."""
    provider = settings.llm_provider
    if provider in {"openai", "openai_compatible"} and settings.llm_api_key:
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            provider_name=provider,
        )
    if provider == "gemini" and settings.llm_api_key:
        return GeminiProvider(api_key=settings.llm_api_key, model=settings.llm_model)
    if provider == "ollama" and settings.llm_model:
        return OllamaProvider(model=settings.llm_model, base_url=settings.llm_base_url)
    return DeterministicFallbackProvider()
