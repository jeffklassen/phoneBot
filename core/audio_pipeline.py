import asyncio
import base64
import json
import logging
from typing import Callable, Awaitable

from core.conversation_engine import ConversationEngine
from hold_detection.detector import HoldDetector
from stt.deepgram_client import DeepgramClient
from tts.elevenlabs_client import TTSStreamer

logger = logging.getLogger(__name__)


class AudioPipeline:
    """
    Wires together the real-time audio components:
    Twilio WS frames → HoldDetector + Deepgram STT → ConversationEngine → ElevenLabs TTS → Twilio WS
    """

    def __init__(
        self,
        conversation_engine: ConversationEngine,
        send_audio_to_twilio: Callable[[bytes], Awaitable[None]],
        send_clear_to_twilio: Callable[[], Awaitable[None]],
        on_action: Callable[[dict], Awaitable[None]],
        stream_sid: str,
    ):
        self._engine = conversation_engine
        self._send_audio = send_audio_to_twilio
        self._send_clear = send_clear_to_twilio
        self._on_action = on_action
        self._stream_sid = stream_sid
        self._tts = TTSStreamer()
        self._paused = False  # Paused during hold
        self._speaking = False  # Currently playing TTS audio

        self._deepgram = DeepgramClient(on_transcript=self._on_transcript)
        self._hold_detector = HoldDetector(
            on_hold_start=self._on_hold_start,
            on_hold_end=self._on_hold_end,
        )

    async def start(self):
        """Start STT and hold detection background tasks."""
        asyncio.create_task(self._deepgram.start())
        asyncio.create_task(self._hold_detector.run())

    def receive_audio(self, mulaw_bytes: bytes):
        """Called for every inbound audio chunk from Twilio."""
        self._hold_detector.feed(mulaw_bytes)
        if not self._paused:
            self._deepgram.send_audio(mulaw_bytes)

    async def _on_transcript(self, transcript: str, is_final: bool):
        if not is_final or self._paused:
            return
        logger.debug("Transcript: %s", transcript)

        # Barge-in: cancel current TTS if playing
        if self._speaking:
            self._tts.cancel()
            await self._send_clear()
            self._speaking = False

        bot_response = await self._engine.process_utterance(transcript)

        for action in bot_response.actions:
            await self._on_action(action)

        if bot_response.say:
            await self._speak(bot_response.say)

    async def _speak(self, text: str):
        self._speaking = True
        try:
            await self._tts.stream(text, self._on_tts_chunk)
        finally:
            self._speaking = False

    async def _on_tts_chunk(self, mulaw_bytes: bytes):
        encoded = base64.b64encode(mulaw_bytes).decode("utf-8")
        await self._send_audio(encoded)

    async def _on_hold_start(self):
        logger.info("Hold start — pausing STT")
        self._paused = True
        if self._speaking:
            self._tts.cancel()
            await self._send_clear()
            self._speaking = False
        # Notify conversation engine
        response = await self._engine.inject_system_event(
            "You are now on hold. Stay silent and wait for a human to return."
        )
        # Don't speak on hold start

    async def _on_hold_end(self, duration_seconds: float):
        logger.info("Hold end after %.1fs — resuming STT", duration_seconds)
        self._paused = False
        response = await self._engine.inject_system_event(
            f"Hold ended after {duration_seconds:.0f} seconds. A human is back. Resume naturally."
        )
        if response and response.say:
            await self._speak(response.say)

    async def stop(self):
        self._tts.cancel()
        await self._deepgram.stop()
        await self._hold_detector.stop()
