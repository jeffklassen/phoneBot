import asyncio
from abc import ABC, abstractmethod
from typing import Callable, Awaitable


class BaseSTTProvider(ABC):
    """Abstract interface for speech-to-text providers."""

    def __init__(self, on_transcript: Callable[[str, bool], Awaitable[None]]):
        self._on_transcript = on_transcript

    @abstractmethod
    async def start(self):
        """Start the STT processing loop."""
        ...

    @abstractmethod
    def send_audio(self, mulaw_bytes: bytes):
        """Feed audio data to the STT provider. Non-blocking."""
        ...

    @abstractmethod
    async def stop(self):
        """Stop the STT processing loop and clean up."""
        ...
