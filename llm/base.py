from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def complete(
        self,
        system: str,
        messages: list[dict],
        max_tokens: int = 512,
    ) -> str:
        """Send a message to the LLM and return the raw text response.

        Args:
            system: System prompt.
            messages: List of {"role": "user"|"assistant", "content": "..."} dicts.
            max_tokens: Maximum tokens in the response.

        Returns:
            The raw text content of the LLM response.
        """
        ...
