"""Fast audio conversion utilities using audioop (C extension)."""
import audioop
import struct


def pcm16_to_mulaw(pcm_data: bytes) -> bytes:
    """Convert 16-bit signed PCM to mulaw. Uses C-level audioop for speed."""
    return audioop.lin2ulaw(pcm_data, 2)


def mulaw_to_pcm16(mulaw_data: bytes) -> bytes:
    """Convert mulaw to 16-bit signed PCM. Uses C-level audioop for speed."""
    return audioop.ulaw2lin(mulaw_data, 2)
