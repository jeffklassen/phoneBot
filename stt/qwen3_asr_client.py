import asyncio
import logging
import os
import tempfile
import wave
from typing import Callable, Awaitable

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


class Qwen3ASR(BaseSTTProvider):
    """Local Qwen3-ASR STT provider via mlx-audio.

    Buffers mulaw audio and transcribes in chunks to approximate
    real-time streaming behavior.
    """

    def __init__(self, on_transcript: Callable[[str, bool], Awaitable[None]]):
        super().__init__(on_transcript)
        self._running = False
        self._audio_buffer = bytearray()
        self._buffer_lock = asyncio.Lock()
        # Transcribe every N seconds of audio
        self._chunk_duration_s = settings.qwen3_asr_chunk_duration_s
        # 8000 samples/sec * 1 byte/sample (mulaw) = 8000 bytes/sec
        self._chunk_size_bytes = int(self._chunk_duration_s * 8000)

    async def start(self):
        self._running = True
        # Pre-load the model
        await _get_model()
        asyncio.create_task(self._transcription_loop())

    async def _transcription_loop(self):
        """Periodically transcribe accumulated audio."""
        while self._running:
            await asyncio.sleep(self._chunk_duration_s)

            async with self._buffer_lock:
                if len(self._audio_buffer) < self._chunk_size_bytes:
                    continue
                chunk = bytes(self._audio_buffer)
                self._audio_buffer.clear()

            if not chunk:
                continue

            try:
                logger.info("STT: transcribing %d bytes of audio", len(chunk))
                transcript = await self._transcribe_mulaw(chunk)
                logger.info("STT: transcript = %r", transcript.strip())
                if transcript.strip():
                    await self._on_transcript(transcript.strip(), True)
            except Exception as e:
                logger.warning("Qwen3-ASR transcription error: %s", e)

    async def _transcribe_mulaw(self, mulaw_bytes: bytes) -> str:
        """Convert mulaw to WAV and transcribe."""
        # Fast C-level mulaw→PCM conversion
        pcm_bytes = mulaw_to_pcm16(mulaw_bytes)

        # Write to temp WAV file (mlx-audio expects a file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            with wave.open(f, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)  # 16-bit
                wav.setframerate(8000)
                wav.writeframes(pcm_bytes)
            tmp_path = f.name

        model = await _get_model()

        def _transcribe_with_lock():
            from core.mlx_lock import mlx_gpu_lock
            with mlx_gpu_lock:
                return model.generate(tmp_path, language="English")

        result = await asyncio.to_thread(_transcribe_with_lock)

        try:
            os.unlink(tmp_path)
        except OSError:
            pass

        return result.text

    def send_audio(self, mulaw_bytes: bytes):
        if self._running:
            # bytearray.extend is atomic under the GIL; the lock is only
            # held during read-and-clear in the transcription loop.
            self._audio_buffer.extend(mulaw_bytes)

    async def stop(self):
        self._running = False
