import asyncio
import logging
import time
from enum import Enum
from typing import Callable, Awaitable, Optional

from config.settings import settings
from hold_detection.audio_analysis import mulaw_to_pcm16, compute_rms, compute_music_ratio

logger = logging.getLogger(__name__)


class HoldState(Enum):
    ACTIVE = "active"
    POSSIBLY_ON_HOLD = "possibly_on_hold"
    ON_HOLD = "on_hold"
    POSSIBLY_RESUMED = "possibly_resumed"


class HoldDetector:
    """Analyzes audio frames to detect hold music and silence."""

    def __init__(
        self,
        on_hold_start: Callable[[], Awaitable[None]],
        on_hold_end: Callable[[float], Awaitable[None]],
    ):
        self._on_hold_start = on_hold_start
        self._on_hold_end = on_hold_end
        self._state = HoldState.ACTIVE
        self._state_since: float = time.monotonic()
        self._hold_started_at: Optional[float] = None
        self._audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._running = False

        # Tuning from settings
        self._silence_threshold = settings.silence_threshold_rms
        self._hold_confirm_ms = settings.hold_confirm_ms
        self._speech_threshold = settings.speech_resume_threshold_rms
        self._speech_confirm_ms = settings.speech_confirm_ms
        self._music_ratio_threshold = settings.music_energy_ratio_threshold

    def feed(self, mulaw_bytes: bytes):
        if self._running:
            self._audio_queue.put_nowait(mulaw_bytes)

    async def run(self):
        self._running = True
        # Buffer ~100ms of audio before analysis (800 samples at 8kHz)
        buffer = bytearray()
        while self._running:
            chunk = await self._audio_queue.get()
            if chunk is None:
                break
            buffer.extend(chunk)
            if len(buffer) >= 800:
                await self._analyze(bytes(buffer[:800]))
                buffer = buffer[800:]

    async def _analyze(self, mulaw_bytes: bytes):
        samples = mulaw_to_pcm16(mulaw_bytes)
        rms = compute_rms(samples)
        music_ratio = compute_music_ratio(samples)
        now = time.monotonic()
        elapsed_ms = (now - self._state_since) * 1000

        is_hold_signal = (rms < self._silence_threshold) or (
            music_ratio > self._music_ratio_threshold and rms > 100
        )
        is_speech = rms > self._speech_threshold

        if self._state == HoldState.ACTIVE:
            if is_hold_signal:
                self._transition(HoldState.POSSIBLY_ON_HOLD)

        elif self._state == HoldState.POSSIBLY_ON_HOLD:
            if not is_hold_signal:
                self._transition(HoldState.ACTIVE)
            elif elapsed_ms >= self._hold_confirm_ms:
                self._transition(HoldState.ON_HOLD)
                self._hold_started_at = now
                logger.info("Hold detected (rms=%.0f, music_ratio=%.2f)", rms, music_ratio)
                await self._on_hold_start()

        elif self._state == HoldState.ON_HOLD:
            if is_speech:
                self._transition(HoldState.POSSIBLY_RESUMED)

        elif self._state == HoldState.POSSIBLY_RESUMED:
            if not is_speech:
                self._transition(HoldState.ON_HOLD)
            elif elapsed_ms >= self._speech_confirm_ms:
                hold_duration = now - (self._hold_started_at or now)
                self._transition(HoldState.ACTIVE)
                logger.info("Hold ended after %.1fs", hold_duration)
                await self._on_hold_end(hold_duration)

    def _transition(self, new_state: HoldState):
        self._state = new_state
        self._state_since = time.monotonic()

    @property
    def is_on_hold(self) -> bool:
        return self._state in (HoldState.ON_HOLD, HoldState.POSSIBLY_ON_HOLD)

    async def stop(self):
        self._running = False
        self._audio_queue.put_nowait(None)
