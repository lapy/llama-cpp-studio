"""Transport helpers shared by the management and inference origins.

The ASGI/HTTP layers own their response objects; these helpers own the parts
that must be identical everywhere: which headers survive a transcode, the
bounded byte budget, and the generator that turns an engine response into a
live encoded stream.
"""

from __future__ import annotations

from typing import AsyncIterable, AsyncIterator, Iterable, Mapping, Optional

from backend.audio.shim.codecs import finalize_wav_bytes, media_type_for
from backend.audio.shim.errors import AudioShimError
from backend.audio.shim.ffmpeg import transcode_stream
from backend.audio.shim.negotiation import AudioTranscodePlan
from backend.audio.shim.sse import sse_audio_pcm

MAX_AUDIO_STREAM_BYTES = 512 * 1024 * 1024

# Hop-by-hop and representation metadata that a transcoded body invalidates.
_DROP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "content-encoding",
        "content-range",
        "content-type",
        "cache-control",
        "accept-ranges",
        "etag",
        "content-md5",
        "digest",
        "content-disposition",
    }
)


def transcode_headers(
    headers: Iterable[tuple[str, str]] | Mapping[str, str],
    plan: AudioTranscodePlan,
) -> list[tuple[str, str]]:
    """Response headers for a body that ffmpeg is about to re-encode."""
    items = headers.items() if isinstance(headers, Mapping) else headers
    output: list[tuple[str, str]] = []
    for key, value in items:
        if key.lower() in _DROP_HEADERS:
            continue
        output.append((key, value))
    output.extend(
        [
            ("content-type", media_type_for(plan.target_codec)),
            ("cache-control", "no-store"),
            ("x-accel-buffering", "no"),
            ("x-studio-audio-transcode", "1"),
            ("x-studio-audio-codec", str(plan.target_codec or "")),
            ("x-studio-audio-source-codec", str(plan.source_codec or "unknown")),
        ]
    )
    return output


async def transcode_response(
    upstream: object,
    plan: AudioTranscodePlan,
    *,
    bitrate: object = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    application: object = None,
    max_output_bytes: int = MAX_AUDIO_STREAM_BYTES,
) -> AsyncIterator[bytes]:
    """Stream an engine audio response through ffmpeg as it arrives.

    ``upstream`` is any object exposing ``aiter_bytes()`` (httpx responses do).
    The decoded form is used rather than raw bytes because compressed upstream
    transfer encodings cannot be fed to ffmpeg.
    """
    if not plan.transcodes or not plan.target_codec:
        raise AudioShimError("Audio transcode plan has no target codec", status_code=400)
    source = upstream.aiter_bytes()
    input_codec = plan.source_codec
    if plan.sse:
        source = sse_audio_pcm(source)
        input_codec = "pcm"
    chunks = transcode_stream(
        source,
        output_codec=plan.target_codec,
        input_codec=input_codec,
        input_sample_rate=plan.input_sample_rate,
        input_channels=plan.input_channels,
        bitrate=bitrate,
        sample_rate=sample_rate,
        channels=channels,
        application=application,
        max_output_bytes=max_output_bytes,
    )
    if plan.target_codec == "wav":
        # WAV needs real RIFF/data sizes; buffering also lets us replace
        # ffmpeg's pipe-style 0xFFFFFFFF fields before clients see them.
        output = bytearray()
        async for chunk in chunks:
            output.extend(chunk)
        yield finalize_wav_bytes(bytes(output))
        return
    async for chunk in chunks:
        yield chunk


async def decode_live_input(
    source: AsyncIterable[bytes],
    *,
    source_codec: Optional[str],
    sample_rate: int,
    channels: int,
    max_output_bytes: int = MAX_AUDIO_STREAM_BYTES,
) -> AsyncIterator[bytes]:
    """Decode a compressed live upload to raw PCM for an engine live handler."""
    async for chunk in transcode_stream(
        source,
        output_codec="pcm",
        input_codec=source_codec,
        sample_rate=sample_rate,
        channels=channels,
        max_output_bytes=max_output_bytes,
    ):
        yield chunk
