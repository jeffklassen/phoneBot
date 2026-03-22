import asyncio
import logging
from typing import AsyncGenerator

import httpx

from config.settings import settings

logger = logging.getLogger(__name__)

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"


async def text_to_mulaw(text: str) -> AsyncGenerator[bytes, None]:
    """Stream TTS audio as raw mulaw 8000Hz bytes from ElevenLabs."""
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


class TTSStreamer:
    """Manages a cancellable TTS stream."""

    def __init__(self):
        self._task: asyncio.Task | None = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self._task and not self._task.done():
            self._task.cancel()

    async def stream(self, text: str, on_chunk: callable):
        self._cancelled = False
        try:
            async for chunk in text_to_mulaw(text):
                if self._cancelled:
                    break
                await on_chunk(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning("ElevenLabs TTS error: %s", e)
