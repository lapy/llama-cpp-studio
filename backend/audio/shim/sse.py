"""Extract streamed speech audio from Server-Sent Events.

Some engines (notably streaming TTS models) answer ``/v1/audio/speech`` with
``text/event-stream`` instead of an audio body. Each ``speech.audio.delta``
event carries base64 raw PCM16 little-endian samples; a client that expects a
WAV/Opus body otherwise receives JSON and plays noise.

This module turns that event stream into the PCM byte stream the rest of the
shim already knows how to encode. It is deliberately tolerant: unknown event
types are ignored, comments and other SSE fields are skipped, and an error
event becomes a transport error rather than a silent truncation.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import AsyncIterable, AsyncIterator, Optional

from backend.audio.shim.errors import AudioShimError


@dataclass
class SSEAudioMeta:
    """Layout hints carried by SSE events when an engine publishes them."""

    sample_rate: Optional[int] = None
    channels: Optional[int] = None


def _pop_event_blocks(buffer: bytearray) -> list[bytes]:
    """Pop complete SSE event blocks from *buffer*."""
    if b"\r" in buffer:
        buffer[:] = bytes(buffer).replace(b"\r\n", b"\n")
    blocks: list[bytes] = []
    while True:
        end = buffer.find(b"\n\n")
        if end < 0:
            break
        blocks.append(bytes(buffer[:end]))
        del buffer[: end + 2]
    return blocks


def _data_payloads(block: bytes) -> list[bytes]:
    values: list[bytes] = []
    for raw_line in block.split(b"\n"):
        line = raw_line.strip()
        if not line.startswith(b"data:"):
            continue
        value = line[len(b"data:") :].strip()
        if value:
            values.append(value)
    return values


def _audio_from_payload(payload: bytes, meta: SSEAudioMeta) -> bytes:
    if payload == b"[DONE]":
        return b""
    try:
        event = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return b""
    if not isinstance(event, dict):
        return b""
    if event.get("type") == "error":
        message = ""
        error = event.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "")
        raise AudioShimError(message or "Audio stream failed", status_code=502)
    for key in ("sample_rate", "sampleRate"):
        if event.get(key):
            try:
                meta.sample_rate = int(event[key])
            except (TypeError, ValueError):
                pass
    for key in ("channels", "channel_count"):
        if event.get(key):
            try:
                meta.channels = int(event[key])
            except (TypeError, ValueError):
                pass
    audio = event.get("audio")
    if not isinstance(audio, str) or not audio:
        return b""
    try:
        return base64.b64decode(audio, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise AudioShimError("Audio stream carried invalid base64 audio", status_code=502) from exc


async def sse_audio_pcm(
    source: AsyncIterable[bytes],
    meta: Optional[SSEAudioMeta] = None,
) -> AsyncIterator[bytes]:
    """Yield PCM chunks from speech SSE frames until ``[DONE]``/EOF."""
    state = meta or SSEAudioMeta()
    buffer = bytearray()
    async for chunk in source:
        if not chunk:
            continue
        buffer.extend(chunk)
        for block in _pop_event_blocks(buffer):
            for payload in _data_payloads(block):
                if payload == b"[DONE]":
                    return
                audio = _audio_from_payload(payload, state)
                if audio:
                    yield audio
    # A final frame without the blank-line terminator still counts.
    if buffer:
        for payload in _data_payloads(bytes(buffer)):
            if payload == b"[DONE]":
                return
            audio = _audio_from_payload(payload, state)
            if audio:
                yield audio


__all__ = ["SSEAudioMeta", "sse_audio_pcm"]
