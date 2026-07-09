"""LLM clients behind a single Protocol.

The pipeline depends on ``BaseLLM`` only, so switching between a local
Ollama model and a cloud API is a one-line config change
(``RAG_LLM_PROVIDER=openai``), not a refactor.
"""

import logging
from typing import Protocol

import httpx

from ragdoc.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the LLM backend is unreachable or returns an error."""


class BaseLLM(Protocol):
    """Minimal chat interface the RAG pipeline needs."""

    def generate(self, system: str, user: str) -> str:
        """Return the model's answer for a system + user message pair."""
        ...


class OllamaLLM:
    """Local models via the Ollama HTTP API (free, offline-capable)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        timeout_s: float = 180.0,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout_s = timeout_s

    def generate(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "options": {"temperature": self._temperature},
                },
                timeout=self._timeout_s,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Ollama request failed ({exc}). Is Ollama running at {self._base_url} "
                f"and is the model pulled? Try: ollama pull {self.model}"
            ) from exc
        return response.json()["message"]["content"].strip()


class OpenAILLM:
    """Cloud models via the OpenAI-compatible chat completions API.

    Implemented with plain httpx (no SDK) so the base dependency set stays
    small; the endpoint also works for any OpenAI-compatible provider.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.1,
        timeout_s: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("RAG_OPENAI_API_KEY must be set for the openai provider")
        self.model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout_s = timeout_s

    def generate(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": self._temperature,
                },
                timeout=self._timeout_s,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc
        return response.json()["choices"][0]["message"]["content"].strip()


def build_llm(settings: Settings) -> BaseLLM:
    """Factory: construct the configured LLM client."""
    if settings.llm_provider == "openai":
        return OpenAILLM(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            timeout_s=settings.llm_timeout_s,
        )
    return OllamaLLM(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        timeout_s=settings.llm_timeout_s,
    )
