import asyncio
import logging
import os
import tempfile
import wave
from typing import Callable, Awaitable

import webrtcvad

from config.settings import settings
from core.audio_convert import mulaw_to_pcm16
from stt.base import BaseSTTProvider

logger = logging.getLogger(__name__)

# Lazy-loaded model
_model = None
_model_lock = asyncio.Lock()


async def _get_model():
    global _model
    async with _model_lock:
        if _model is None:
            logger.info("Loading Qwen3-ASR model: %s", settings.qwen3_asr_model)
            from mlx_audio.stt.utils import load
            _model = await asyncio.to_thread(
                load, settings.qwen3_asr_model
            )
            logger.info("Qwen3-ASR model loaded")
    return _model


# VAD constants for 8kHz mulaw audio
# webrtcvad needs 16-bit PCM at 8kHz in 10ms, 20ms, or 30ms frames
FRAME_DURATION_MS = 30
FRAME_SIZE_MULAW = 8000 * FRAME_DURATION_MS // 1000  # 240 bytes per 30ms frame
FRAME_SIZE_PCM = FRAME_SIZE_MULAW * 2  # 480 bytes (16-bit)

# How long silence must last after speech to consider the utterance done
SILENCE_AFTER_SPEECH_MS = 800
SILENCE_FRAMES_NEEDED = SILENCE_AFTER_SPEECH_MS // FRAME_DURATION_MS  # ~27 frames

# Minimum speech duration to bother transcribing (avoid noise blips)
MIN_SPEECH_MS = 300
MIN_SPEECH_FRAMES = MIN_SPEECH_MS // FRAME_DURATION_MS


class Qwen3ASR(BaseSTTProvider):
    """Local Qwen3-ASR STT with VAD-based speech boundary detection.

    Instead of fixed-time chunks, uses webrtcvad to detect when the
    speaker starts and stops talking, then transcribes complete utterances.
    """

    def __init__(self, on_transcript: Callable[[str, bool], Awaitable[None]]):
        super().__init__(on_transcript)
        self._running = False

        # VAD setup — aggressiveness 2 (0=least, 3=most aggressive filtering)
        self._vad = webrtcvad.Vad(2)

        # State machine: IDLE → SPEAKING → TRAILING_SILENCE → transcribe → IDLE
        self._state = "IDLE"
        self._speech_buffer = bytearray()  # mulaw bytes of current utterance
        self._speech_frame_count = 0
        self._silence_frame_count = 0

        # Frame accumulator (audio arrives in arbitrary chunk sizes)
        self._frame_buffer = bytearray()

    async def start(self):
        self._running = True
        await _get_model()
        asyncio.create_task(self._vad_loop())

    async def _vad_loop(self):
        """Process accumulated frames through VAD."""
        while self._running:
            await asyncio.sleep(0.03)  # ~30ms, match frame duration

            # Process all complete frames in the buffer
            while len(self._frame_buffer) >= FRAME_SIZE_MULAW:
                mulaw_frame = bytes(self._frame_buffer[:FRAME_SIZE_MULAW])
                del self._frame_buffer[:FRAME_SIZE_MULAW]

                # Convert to PCM for VAD (webrtcvad needs 16-bit PCM)
                pcm_frame = mulaw_to_pcm16(mulaw_frame)

                try:
                    is_speech = self._vad.is_speech(pcm_frame, 8000)
                except Exception:
                    continue

                if self._state == "IDLE":
                    if is_speech:
                        self._state = "SPEAKING"
                        self._speech_buffer = bytearray(mulaw_frame)
                        self._speech_frame_count = 1
                        self._silence_frame_count = 0
                        logger.debug("VAD: speech started")

                elif self._state == "SPEAKING":
                    self._speech_buffer.extend(mulaw_frame)
                    if is_speech:
                        self._speech_frame_count += 1
                        self._silence_frame_count = 0
                    else:
                        self._silence_frame_count += 1
                        if self._silence_frame_count >= SILENCE_FRAMES_NEEDED:
                            # Speaker stopped — transcribe if enough speech
                            if self._speech_frame_count >= MIN_SPEECH_FRAMES:
                                logger.info(
                                    "VAD: speech ended (%.1fs speech, %.1fs silence)",
                                    self._speech_frame_count * FRAME_DURATION_MS / 1000,
                                    self._silence_frame_count * FRAME_DURATION_MS / 1000,
                                )
                                await self._transcribe_and_callback(
                                    bytes(self._speech_buffer)
                                )
                            else:
                                logger.debug("VAD: speech too short, ignoring")
                            self._state = "IDLE"
                            self._speech_buffer.clear()
                            self._speech_frame_count = 0
                            self._silence_frame_count = 0

    async def _transcribe_and_callback(self, mulaw_bytes: bytes):
        """Convert mulaw to WAV and transcribe."""
        pcm_bytes = mulaw_to_pcm16(mulaw_bytes)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            with wave.open(f, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(pcm_bytes)
            tmp_path = f.name

        model = await _get_model()

        def _transcribe_with_lock():
            from core.mlx_lock import mlx_gpu_lock
            with mlx_gpu_lock:
                return model.generate(tmp_path, language="English")

        try:
            result = await asyncio.to_thread(_transcribe_with_lock)
            transcript = result.text.strip()
            logger.info("STT: transcript = %r", transcript)
            if transcript:
                await self._on_transcript(transcript, True)
        except Exception as e:
            logger.warning("Qwen3-ASR transcription error: %s", e)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def send_audio(self, mulaw_bytes: bytes):
        if self._running:
            self._frame_buffer.extend(mulaw_bytes)

    async def stop(self):
        self._running = False
        # Transcribe any remaining speech
        if self._speech_frame_count >= MIN_SPEECH_FRAMES:
            await self._transcribe_and_callback(bytes(self._speech_buffer))
