import asyncio
import logging
from typing import AsyncGenerator

import numpy as np

from config.settings import settings
from core.audio_convert import pcm16_to_mulaw
from tts.base import BaseTTSProvider

logger = logging.getLogger(__name__)

# Lazy-loaded to avoid import cost when not using this provider
_model = None
_model_lock = asyncio.Lock()


async def _get_model():
    global _model
    async with _model_lock:
        if _model is None:
            logger.info("Loading Qwen3-TTS model: %s", settings.qwen3_tts_model)
            from mlx_audio.tts.utils import load_model
            _model = await asyncio.to_thread(
                load_model, model_path=settings.qwen3_tts_model
            )
            logger.info("Qwen3-TTS model loaded")
    return _model


def _generate_and_convert(model, generate_kwargs: dict) -> bytes:
    """Run TTS generation + conversion in a worker thread. Returns mulaw bytes."""
    from core.mlx_lock import mlx_gpu_lock
    with mlx_gpu_lock:
        results = list(model.generate(**generate_kwargs))
    all_mulaw = bytearray()

    for result in results:
        audio = result.audio

        # Convert mlx array to numpy if needed
        if hasattr(audio, "tolist") and not isinstance(audio, np.ndarray):
            audio = np.array(audio.tolist(), dtype=np.float32)
        elif not isinstance(audio, np.ndarray):
            continue

        # Resample from model sample rate to 8000Hz
        source_rate = getattr(result, "sample_rate", 24000)
        target_rate = 8000
        if source_rate != target_rate:
            ratio = target_rate / source_rate
            num_samples = int(len(audio) * ratio)
            indices = np.linspace(0, len(audio) - 1, num_samples).astype(int)
            audio = audio[indices]

        # Normalize and convert to 16-bit PCM
        if audio.dtype in (np.float32, np.float64):
            audio = np.clip(audio, -1.0, 1.0)
            pcm16 = (audio * 32767).astype(np.int16)
        else:
            pcm16 = audio.astype(np.int16)

        # Convert to mulaw using fast C extension
        mulaw_bytes = pcm16_to_mulaw(pcm16.tobytes())
        all_mulaw.extend(mulaw_bytes)

    return bytes(all_mulaw)


class Qwen3TTS(BaseTTSProvider):
    """Local Qwen3-TTS provider via mlx-audio."""

    async def text_to_mulaw(self, text: str) -> AsyncGenerator[bytes, None]:
        model = await _get_model()

        generate_kwargs = {
            "text": text,
            "voice": settings.qwen3_tts_voice or None,
            "speed": settings.qwen3_tts_speed,
        }
        if settings.qwen3_tts_ref_audio:
            generate_kwargs["ref_audio"] = settings.qwen3_tts_ref_audio

        # Run generation + conversion entirely in a thread
        mulaw_bytes = await asyncio.to_thread(
            _generate_and_convert, model, generate_kwargs
        )

        # Yield in 320-byte chunks (20ms at 8kHz mulaw)
        for i in range(0, len(mulaw_bytes), 320):
            chunk = mulaw_bytes[i : i + 320]
            if chunk:
                yield chunk
