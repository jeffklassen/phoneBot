from config.settings import settings
from tts.base import BaseTTSProvider, TTSStreamer


def create_tts_provider() -> BaseTTSProvider:
    """Factory: create TTS provider based on config."""
    provider = settings.tts_provider
    if provider == "elevenlabs":
        from tts.elevenlabs_client import ElevenLabsTTS
        return ElevenLabsTTS()
    elif provider == "qwen3":
        from tts.qwen3_tts_client import Qwen3TTS
        return Qwen3TTS()
    else:
        raise ValueError(f"Unknown TTS provider: {provider}. Use 'elevenlabs' or 'qwen3'.")


def create_tts_streamer() -> TTSStreamer:
    """Create a TTSStreamer with the configured provider."""
    return TTSStreamer(create_tts_provider())


__all__ = ["create_tts_provider", "create_tts_streamer", "BaseTTSProvider", "TTSStreamer"]
