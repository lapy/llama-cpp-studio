"""Stream WAV payloads as raw PCM.

ffmpeg's WAV demuxer is not pipe-friendly: with non-seekable input it ignores
``-probesize`` and waits for roughly 100 KiB or EOF before emitting anything
(FFmpeg ticket #7002). A live TTS stream is far smaller than that, so feeding
WAV to ffmpeg would add seconds of latency.

The shim therefore parses the RIFF header itself -- it is tiny and
self-describing -- and forwards the data chunk as named raw PCM. That is also
what an engine should have returned in the first place for streaming.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import AsyncIterable, AsyncIterator, Optional

from backend.audio.shim.errors import AudioTranscodeError

MAX_WAV_HEADER_BYTES = 256 * 1024

_FORMAT_TAGS = {
    # (format tag, bits per sample) -> ffmpeg raw sample format
    (1, 16): "s16le",
    (1, 24): "s24le",
    (1, 32): "s32le",
    (3, 32): "f32le",
    (3, 64): "f64le",
}


@dataclass(frozen=True)
class WavHeader:
    sample_rate: int
    channels: int
    bits_per_sample: int
    sample_format: str
    data_offset: int


def _parse_header(buffer: bytearray) -> Optional[WavHeader]:
    """Return a parsed header, or ``None`` when more bytes are needed."""
    if len(buffer) < 12:
        return None
    if buffer[:4] != b"RIFF" or buffer[8:12] != b"WAVE":
        raise AudioTranscodeError("Audio response is labelled WAV but has no RIFF/WAVE header")
    offset = 12
    fmt: Optional[tuple[int, int, int, int]] = None  # tag, channels, rate, bits
    while offset + 8 <= len(buffer):
        chunk_id = bytes(buffer[offset : offset + 4])
        chunk_size = struct.unpack_from("<I", buffer, offset + 4)[0]
        body = offset + 8
        if chunk_id == b"data":
            if fmt is None:
                # A malformed stream may put data before fmt; wait for more
                # bytes only if a fmt chunk can still arrive.
                return None
            tag, channels, rate, bits = fmt
            sample_format = _FORMAT_TAGS.get((tag, bits))
            if sample_format is None:
                raise AudioTranscodeError(
                    "Streaming WAV conversion supports PCM 16/24/32-bit and "
                    f"float 32/64-bit, not format tag {tag} with {bits} bits"
                )
            if channels <= 0 or rate <= 0:
                raise AudioTranscodeError("WAV header declares an invalid audio layout")
            return WavHeader(
                sample_rate=rate,
                channels=channels,
                bits_per_sample=bits,
                sample_format=sample_format,
                data_offset=body,
            )
        if body + chunk_size > len(buffer):
            return None
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise AudioTranscodeError("WAV fmt chunk is too short")
            tag, channels, rate, _byte_rate, _block_align, bits = struct.unpack_from(
                "<HHIIHH", buffer, body
            )
            if tag == 0xFFFE and chunk_size >= 40:
                # WAVE_FORMAT_EXTENSIBLE: the first two bytes of the
                # sub-format GUID are the actual format tag.
                tag = struct.unpack_from("<H", buffer, body + 24)[0]
            fmt = (tag, channels, rate, bits)
        offset = body + chunk_size + (chunk_size % 2)
    return None


async def prepare_wav_stream(
    source: AsyncIterable[bytes],
    *,
    max_header_bytes: int = MAX_WAV_HEADER_BYTES,
) -> tuple[WavHeader, AsyncIterator[bytes]]:
    """Consume the WAV header and return it plus a PCM-only payload stream."""
    buffer = bytearray()
    iterator = source.__aiter__()
    header: Optional[WavHeader] = None
    while header is None:
        try:
            chunk = await iterator.__anext__()
        except StopAsyncIteration:
            break
        if chunk:
            buffer.extend(chunk)
        if len(buffer) > max_header_bytes:
            raise AudioTranscodeError("WAV header exceeds the streaming limit")
        header = _parse_header(buffer)
    if header is None:
        raise AudioTranscodeError("WAV response ended before its data chunk")
    pending = bytes(buffer[header.data_offset :])

    async def payload() -> AsyncIterator[bytes]:
        if pending:
            yield pending
        async for rest in iterator:
            if rest:
                yield rest

    return header, payload()


__all__ = ["WavHeader", "prepare_wav_stream"]
