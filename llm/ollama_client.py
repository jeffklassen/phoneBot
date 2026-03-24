import asyncio
import logging

import httpx

from config.settings import settings
from llm.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class OllamaLLM(BaseLLMProvider):
    """Local Ollama LLM provider."""

    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 512,
    ) -> str:
        ollama_messages = []
        if system:
            ollama_messages.append({"role": "system", "content": system})
        ollama_messages.extend(messages)

        payload = {
            "model": settings.llm_model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
            },
        }

        # Use synchronous httpx — callers must wrap in to_thread if needed
        response = httpx.post(
            f"{settings.ollama_base_url}/api/chat",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]
