import anthropic

from config.settings import settings
from llm.base import BaseLLMProvider


class AnthropicLLM(BaseLLMProvider):
    """Anthropic API provider using the anthropic SDK."""

    def __init__(self):
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 512,
    ) -> str:
        response = self._client.messages.create(
            model=settings.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        return response.content[0].text
