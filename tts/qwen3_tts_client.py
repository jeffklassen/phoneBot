import asyncio
import io
import logging
import struct
from typing import AsyncGenerator

from config.settings import settings
from tts.base import BaseTTSProvider

logger = logging.getLogger(__name__)

# Lazy-loaded to avoid import cost when not using this provider
_model = None
_model_lock = asyncio.Lock()


def _pcm16_to_mulaw(pcm_data: bytes) -> bytes:
    """Convert 16-bit PCM samples to mulaw 8-bit samples."""
    MULAW_BIAS = 33
    MULAW_MAX = 0x1FFF

    mulaw_bytes = bytearray()
    for i in range(0, len(pcm_data), 2):
        if i + 1 >= len(pcm_data):
            break
        sample = struct.unpack_from("<h", pcm_data, i)[0]

        sign = 0x80 if sample < 0 else 0
        sample = min(abs(sample), MULAW_MAX)
        sample += MULAW_BIAS

        exponent = 7
        for exp in range(7, -1, -1):
            if sample >= (1 << (exp + 3)):
                exponent = exp
                break

        mantissa = (sample >> (exponent + 3)) & 0x0F
        mulaw_byte = ~(sign | (exponent << 4) | mantissa) & 0xFF
        mulaw_bytes.append(mulaw_byte)

    return bytes(mulaw_bytes)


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

        # Run generation in a thread to avoid blocking the event loop
        results = await asyncio.to_thread(
            lambda: list(model.generate(**generate_kwargs))
        )

        for result in results:
            audio = result.audio
            # mlx-audio returns numpy array, convert to 16-bit PCM
            import numpy as np
            if hasattr(audio, "tolist"):
                # Resample from model sample rate (typically 24000) to 8000Hz
                source_rate = getattr(result, "sample_rate", 24000)
                target_rate = 8000
                if source_rate != target_rate:
                    ratio = target_rate / source_rate
                    num_samples = int(len(audio) * ratio)
                    indices = np.linspace(0, len(audio) - 1, num_samples).astype(int)
                    audio = audio[indices]

                # Normalize and convert to 16-bit PCM
                if audio.dtype == np.float32 or audio.dtype == np.float64:
                    audio = np.clip(audio, -1.0, 1.0)
                    pcm16 = (audio * 32767).astype(np.int16)
                else:
                    pcm16 = audio.astype(np.int16)

                pcm_bytes = pcm16.tobytes()
                mulaw_bytes = _pcm16_to_mulaw(pcm_bytes)

                # Yield in 320-byte chunks (20ms at 8kHz mulaw)
                for i in range(0, len(mulaw_bytes), 320):
                    chunk = mulaw_bytes[i : i + 320]
                    if chunk:
                        yield chunk
