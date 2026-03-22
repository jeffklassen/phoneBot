import math
import struct
from typing import Optional

import numpy as np

# mulaw decode table (ITU-T G.711)
_MULAW_DECODE = None


def _get_mulaw_table() -> list[int]:
    global _MULAW_DECODE
    if _MULAW_DECODE is None:
        table = []
        for i in range(256):
            byte = ~i & 0xFF
            sign = -1 if (byte & 0x80) else 1
            exponent = (byte >> 4) & 0x07
            mantissa = byte & 0x0F
            sample = (mantissa << (exponent + 3)) + (0x84 << exponent) - 0x84
            table.append(sign * sample)
        _MULAW_DECODE = table
    return _MULAW_DECODE


def mulaw_to_pcm16(mulaw_bytes: bytes) -> np.ndarray:
    """Decode mulaw bytes to int16 PCM samples."""
    table = _get_mulaw_table()
    return np.array([table[b] for b in mulaw_bytes], dtype=np.int16)


def compute_rms(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))


def compute_music_ratio(samples: np.ndarray, sample_rate: int = 8000) -> float:
    """Return fraction of spectral energy in the 200–3500 Hz music band."""
    if len(samples) < 64:
        return 0.0
    fft = np.abs(np.fft.rfft(samples.astype(np.float32)))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    music_mask = (freqs >= 200) & (freqs <= 3500)
    total_energy = np.sum(fft) + 1e-10
    music_energy = np.sum(fft[music_mask])
    return float(music_energy / total_energy)


def compute_spectral_variance(samples: np.ndarray) -> float:
    if len(samples) < 64:
        return 0.0
    fft = np.abs(np.fft.rfft(samples.astype(np.float32)))
    return float(np.std(fft))
