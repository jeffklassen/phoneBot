import logging
from typing import AsyncGenerator

import httpx

from config.settings import settings
from tts.base import BaseTTSProvider

logger = logging.getLogger(__name__)

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"


class ElevenLabsTTS(BaseTTSProvider):
    """ElevenLabs cloud TTS provider."""

    async def text_to_mulaw(self, text: str) -> AsyncGenerator[bytes, None]:
        url = ELEVENLABS_URL.format(voice_id=settings.elevenlabs_voice_id)
        headers = {
            "xi-api-key": settings.elevenlabs_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "model_id": settings.elevenlabs_model_id,
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            "output_format": "ulaw_8000",
        }
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=320):
                    if chunk:
                        yield chunk
