from config.settings import settings
from llm.base import BaseLLMProvider


def create_llm_provider() -> BaseLLMProvider:
    """Factory: create LLM provider based on config."""
    provider = settings.llm_provider
    if provider == "anthropic":
        from llm.anthropic_client import AnthropicLLM
        return AnthropicLLM()
    elif provider == "claude-code":
        from llm.claude_code_client import ClaudeCodeLLM
        return ClaudeCodeLLM()
    elif provider == "ollama":
        from llm.ollama_client import OllamaLLM
        return OllamaLLM()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Use 'anthropic', 'claude-code', or 'ollama'.")


__all__ = ["create_llm_provider", "BaseLLMProvider"]
