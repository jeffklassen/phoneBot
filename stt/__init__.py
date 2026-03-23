from typing import Callable, Awaitable

from config.settings import settings
from stt.base import BaseSTTProvider


def create_stt_provider(on_transcript: Callable[[str, bool], Awaitable[None]]) -> BaseSTTProvider:
    """Factory: create STT provider based on config."""
    provider = settings.stt_provider
    if provider == "deepgram":
        from stt.deepgram_client import DeepgramSTT
        return DeepgramSTT(on_transcript)
    elif provider == "qwen3":
        from stt.qwen3_asr_client import Qwen3ASR
        return Qwen3ASR(on_transcript)
    else:
        raise ValueError(f"Unknown STT provider: {provider}. Use 'deepgram' or 'qwen3'.")


__all__ = ["create_stt_provider", "BaseSTTProvider"]
