import asyncio
import json
import logging
from typing import Callable, Awaitable

import websockets

from config.settings import settings

logger = logging.getLogger(__name__)

DEEPGRAM_WS_URL = (
    "wss://api.deepgram.com/v1/listen"
    "?encoding=mulaw&sample_rate=8000"
    "&model=nova-2-phonecall"
    "&interim_results=true"
    "&endpointing=300"
    "&utterance_end_ms=1500"
)


class DeepgramClient:
    """Streams mulaw audio to Deepgram and fires callbacks on transcripts."""

    def __init__(self, on_transcript: Callable[[str, bool], Awaitable[None]]):
        self._on_transcript = on_transcript
        self._ws = None
        self._send_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._running = False

    async def start(self):
        self._running = True
        headers = {"Authorization": f"Token {settings.deepgram_api_key}"}
        async with websockets.connect(DEEPGRAM_WS_URL, additional_headers=headers) as ws:
            self._ws = ws
            await asyncio.gather(self._sender(ws), self._receiver(ws))

    async def _sender(self, ws):
        while self._running:
            chunk = await self._send_queue.get()
            if chunk is None:
                break
            try:
                await ws.send(chunk)
            except Exception as e:
                logger.warning("Deepgram send error: %s", e)
                break

    async def _receiver(self, ws):
        async for message in ws:
            try:
                data = json.loads(message)
                if data.get("type") == "Results":
                    alt = data.get("channel", {}).get("alternatives", [{}])[0]
                    transcript = alt.get("transcript", "").strip()
                    is_final = data.get("is_final", False)
                    if transcript:
                        await self._on_transcript(transcript, is_final)
            except Exception as e:
                logger.warning("Deepgram receive error: %s", e)

    def send_audio(self, mulaw_bytes: bytes):
        """Non-blocking enqueue of audio bytes."""
        if self._running:
            self._send_queue.put_nowait(mulaw_bytes)

    async def stop(self):
        self._running = False
        self._send_queue.put_nowait(None)
        self._ws = None
