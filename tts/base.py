import asyncio
import logging
from abc import ABC, abstractmethod
from typing import AsyncGenerator

logger = logging.getLogger(__name__)


class BaseTTSProvider(ABC):
    """Abstract interface for text-to-speech providers."""

    @abstractmethod
    async def text_to_mulaw(self, text: str) -> AsyncGenerator[bytes, None]:
        """Stream TTS audio as raw mulaw 8000Hz bytes."""
        yield b""  # pragma: no cover


class TTSStreamer:
    """Manages a cancellable TTS stream. Works with any TTS provider."""

    def __init__(self, provider: BaseTTSProvider):
        self._provider = provider
        self._task: asyncio.Task | None = None
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        if self._task and not self._task.done():
            self._task.cancel()

    async def stream(self, text: str, on_chunk: callable):
        self._cancelled = False
        try:
            async for chunk in self._provider.text_to_mulaw(text):
                if self._cancelled:
                    break
                await on_chunk(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning("TTS error: %s", e)
