"""Audio transport policy for the native inference dataplane.

The dataplane is generic: it resolves a model, acquires its engine generation,
and forwards bytes. Audio is the one route family whose request/response shape
can be negotiated per client and per engine codec, so that policy lives here
instead of widening ``dataplane.py`` with audio branches.

Two directions are handled:

* **live request** — a chunked body under ``/v1/audio/**/live`` is forwarded
  incrementally. If the engine does not declare the client's compressed codec,
  the body is decoded to raw PCM on the fly and the engine query is completed
  with the PCM layout it expects.
* **audio response** — if the engine answers with a different codec than the
  client requested (usually WAV for Opus/MP3), the response is re-encoded as it
  arrives. A response the engine already speaks passes through untouched.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, replace
from typing import Any, AsyncIterator, Mapping, Optional
from urllib.parse import parse_qs

from backend.audio.routing import is_audio_api_path, multipart_field_value
from backend.audio.shim import (
    ACTION_ENCODE,
    AudioShimError,
    AudioTranscodePlan,
    codec_for_content_type,
    decode_live_input,
    ffmpeg_available,
    media_type_for,
    pcm_layout_from_query,
    plan_input,
    plan_output,
    requested_output_codec,
    support_for_engine,
    transcode_headers,
    transcode_response,
)
from backend.proxy.studio.cors import cors_headers

AUDIO_FIRST_CHUNK_TIMEOUT = 30.0
# Streaming speech engines emit raw PCM16; 24 kHz mono is the common modern
# TTS layout (Qwen3-TTS, PocketTTS, Higgs Audio). A query/body sample_rate or
# channels override wins when a deployment uses another native layout.
DEFAULT_SPEECH_PCM_RATE = 24_000
DEFAULT_SPEECH_PCM_CHANNELS = 1
# One ffmpeg process per transformed stream. Bound them so a burst of audio
# requests cannot exhaust host CPU/memory; excess requests wait for a slot.
_TRANSCODE_SLOTS = asyncio.Semaphore(8)


def _headers(scope: Mapping[str, Any]) -> dict[str, str]:
    return {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers", [])
    }


def _model_from_scope(scope: Mapping[str, Any]) -> str:
    headers = _headers(scope)
    for name in ("x-studio-model", "x-llama-swap-model"):
        value = headers.get(name, "").strip()
        if value:
            return value
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "model" and values:
            return values[0].strip()
    return ""


def multipart_model(scope: Mapping[str, Any], body: bytes) -> str:
    """Resolve a model id from a buffered multipart body when needed."""
    if not body:
        return ""
    return multipart_field_value(body, _headers(scope).get("content-type", ""))


def is_live_audio_request(scope: Mapping[str, Any]) -> bool:
    """True for an audio body that must be forwarded incrementally.

    The decision is transport-shaped, not path-shaped: a POST in the native
    audio family with a raw/audio content type and a model resolvable without
    reading the body is a stream. JSON and multipart bodies keep their buffered
    model-resolution paths, so a new engine live route needs no Studio change.
    """
    if str(scope.get("method", "")).upper() != "POST":
        return False
    path = str(scope.get("path", ""))
    # The native proxy strips Studio's /audioapi alias before upstream
    # dispatch; detect the live transport on the same logical path.
    if path.startswith("/audioapi/"):
        path = path[len("/audioapi") :]
    if not is_audio_api_path(path):
        return False
    headers = _headers(scope)
    content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type and not (
        content_type.startswith("audio/") or content_type == "application/octet-stream"
    ):
        return False
    if not content_type:
        # Raw PCM clients often send only the layout query.
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        if not any(key in query for key in ("sample_format", "sample_rate", "channels")):
            return False
    return bool(_model_from_scope(scope))


@dataclass(frozen=True)
class LiveAudioRequest:
    """A live request body, possibly wrapped in a streaming decoder."""

    stream: AsyncIterator[bytes]
    content_type: Optional[str] = None
    extra_query: tuple[tuple[str, str], ...] = ()
    plan: AudioTranscodePlan = AudioTranscodePlan()


def prepare_live_request(
    scope: Mapping[str, Any],
    engine_id: str,
    body_stream: AsyncIterator[bytes],
    trace: dict[str, Any],
) -> LiveAudioRequest:
    """Decide (and apply) request-side codec conversion for a live body."""
    headers = _headers(scope)
    content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    source = codec_for_content_type(content_type)
    plan = plan_input(engine_id=engine_id, source_codec=source, live=True)

    async def counted() -> AsyncIterator[bytes]:
        async for chunk in body_stream:
            trace["input_bytes"] = int(trace.get("input_bytes") or 0) + len(chunk)
            yield chunk

    if not plan.transcodes:
        return LiveAudioRequest(stream=counted(), plan=plan)

    rate, channels = pcm_layout_from_query(scope.get("query_string", b"").decode("latin-1"))
    decoded = decode_live_input(
        counted(),
        source_codec=source,
        sample_rate=rate,
        channels=channels,
    )

    async def bounded() -> AsyncIterator[bytes]:
        async with _TRANSCODE_SLOTS:
            async for chunk in decoded:
                yield chunk

    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    extra: list[tuple[str, str]] = []
    if "sample_format" not in query:
        extra.append(("sample_format", "s16le"))
    if "sample_rate" not in query:
        extra.append(("sample_rate", str(rate)))
    if "channels" not in query:
        extra.append(("channels", str(channels)))
    return LiveAudioRequest(
        stream=bounded(),
        content_type="application/octet-stream",
        extra_query=tuple(extra),
        plan=plan,
    )


def _logical_path(scope: Mapping[str, Any]) -> str:
    path = str(scope.get("path", ""))
    if path.startswith("/audioapi/"):
        path = path[len("/audioapi") :]
    return path.rstrip("/")


def _layout_value(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if 0 < parsed <= 384_000 else default


def _speech_layout(scope: Mapping[str, Any], payload: Mapping[str, Any]) -> tuple[int, int]:
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    rate = (
        payload.get("sample_rate")
        or (query.get("sample_rate") or [""])[0]
        or DEFAULT_SPEECH_PCM_RATE
    )
    channels = (
        payload.get("channels") or (query.get("channels") or [""])[0] or DEFAULT_SPEECH_PCM_CHANNELS
    )
    return (
        _layout_value(rate, DEFAULT_SPEECH_PCM_RATE),
        _layout_value(channels, DEFAULT_SPEECH_PCM_CHANNELS),
    )


def prepare_speech_request(
    scope: Mapping[str, Any],
    engine_id: str,
    body: bytes,
) -> bytes:
    """Ask a streaming speech engine for PCM before the shim encodes output.

    Streaming TTS models commonly reject ``response_format=wav``/``opus`` and
    expose only SSE PCM16 deltas. Requesting PCM is the portable engine-side
    form: an offline engine that falls through to WAV still works, while a
    streaming engine returns the deltas the shim unwraps. The client's target
    codec and the PCM layout are kept on the request scope for the response
    planner.
    """
    if not _is_speech_path(_logical_path(scope)):
        return body
    payload = _json_payload(body)
    if not payload:
        return body
    headers = _headers(scope)
    requested = requested_output_codec(
        body=payload,
        query=scope.get("query_string", b"").decode("latin-1"),
        accept=headers.get("accept"),
    )
    scope["studio.audio_requested_codec"] = requested
    rate, channels = _speech_layout(scope, payload)
    scope["studio.audio_pcm_rate"] = rate
    scope["studio.audio_pcm_channels"] = channels
    if requested in ("json", "b64_json", "pcm"):
        return body
    support = support_for_engine(engine_id)
    # Only an explicitly declared native codec may skip the PCM request. The
    # conservative baseline says "wav" for offline engines, but streaming
    # engines in that same baseline reject response_format=wav with
    # "streaming speech currently supports response_format=pcm".
    if requested and support.declared and requested in support.output:
        return body
    if payload.get("response_format") == "pcm":
        return body
    payload["response_format"] = "pcm"
    return json.dumps(payload, separators=(",", ":")).encode()


def _is_speech_path(path: str) -> bool:
    return str(path or "").rstrip("/").endswith("/v1/audio/speech")


def _json_payload(body: bytes) -> dict[str, Any]:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def response_plan(
    scope: Mapping[str, Any],
    engine_id: str,
    upstream_path: str,
    body: bytes,
    upstream: Any,
) -> Optional[AudioTranscodePlan]:
    """Plan response transcoding from the engine's actual content type."""
    if not is_audio_api_path(upstream_path):
        return None
    if engine_id and not support_for_engine(engine_id).audio:
        return None
    content_type = upstream.headers.get("content-type", "")
    media = content_type.split(";", 1)[0].strip().lower()
    headers = _headers(scope)
    if "studio.audio_requested_codec" in scope:
        requested = scope.get("studio.audio_requested_codec")
    else:
        requested = requested_output_codec(
            body=_json_payload(body),
            query=scope.get("query_string", b"").decode("latin-1"),
            accept=headers.get("accept"),
        )
    rate = int(scope.get("studio.audio_pcm_rate") or DEFAULT_SPEECH_PCM_RATE)
    channels = int(scope.get("studio.audio_pcm_channels") or DEFAULT_SPEECH_PCM_CHANNELS)
    if requested is None and media == "audio/pcm" and _is_speech_path(upstream_path):
        # Studio's speech default is WAV; a streaming engine that answered in
        # raw PCM must still become a playable WAV unless the client asked PCM.
        requested = "wav"
    if media == "text/event-stream":
        if not _is_speech_path(upstream_path) or requested in ("json", "b64_json"):
            return None
        target = requested or "wav"
        return AudioTranscodePlan(
            action=ACTION_ENCODE,
            source_codec="pcm",
            target_codec=target,
            media_type=media_type_for(target),
            reason="streaming speech SSE carries raw PCM",
            engine=support_for_engine(engine_id).engine,
            sse=True,
            input_sample_rate=rate,
            input_channels=channels,
        )
    if not media or "json" in media:
        return None
    plan = plan_output(
        engine_id=engine_id,
        requested=requested,
        upstream_content_type=content_type,
        status_code=int(getattr(upstream, "status_code", 200)),
    )
    if plan.transcodes and plan.source_codec == "pcm":
        plan = replace(
            plan,
            input_sample_rate=rate,
            input_channels=channels,
        )
    return plan if plan.transcodes else None


async def stream_response(
    send: Any,
    upstream: Any,
    plan: AudioTranscodePlan,
    *,
    origin: str,
    trace: dict[str, Any],
) -> tuple[int, int]:
    """Stream a transcoded audio response; returns ``(status, output_bytes)``."""
    async with _TRANSCODE_SLOTS:
        return await _stream_response_locked(send, upstream, plan, origin=origin, trace=trace)


async def _stream_response_locked(
    send: Any,
    upstream: Any,
    plan: AudioTranscodePlan,
    *,
    origin: str,
    trace: dict[str, Any],
) -> tuple[int, int]:
    """Stream a transcoded audio response; returns ``(status, output_bytes)``.

    The first encoded packet is awaited before response headers are sent, so a
    codec failure still produces a real 4xx/5xx JSON error. Failures after the
    stream started can only end the body; they are recorded in the trace.
    """
    if not ffmpeg_available():
        raise AudioShimError(
            "ffmpeg is not installed; compressed audio conversion is unavailable",
            status_code=503,
        )
    iterator = transcode_response(upstream, plan)
    try:
        first = await asyncio.wait_for(iterator.__anext__(), AUDIO_FIRST_CHUNK_TIMEOUT)
    except StopAsyncIteration as exc:
        await iterator.aclose()
        raise AudioShimError("Audio conversion produced no output", status_code=502) from exc
    except asyncio.TimeoutError as exc:
        await iterator.aclose()
        raise AudioShimError("Audio conversion timed out", status_code=504) from exc
    except AudioShimError:
        await iterator.aclose()
        raise
    except ValueError as exc:
        await iterator.aclose()
        raise AudioShimError(str(exc), status_code=400) from exc

    started = time.monotonic()
    trace["state"] = "streaming"
    trace["response_transport"] = "audio_transcode"
    headers = [(key, value) for key, value in transcode_headers(upstream.headers.items(), plan)]
    await send(
        {
            "type": "http.response.start",
            "status": int(upstream.status_code),
            "headers": [(key.encode("latin-1"), value.encode("latin-1")) for key, value in headers]
            + cors_headers(origin),
        }
    )
    output_bytes = 0
    try:
        if first:
            output_bytes += len(first)
            trace["first_byte_ms"] = (time.monotonic() - started) * 1000
            await send({"type": "http.response.body", "body": first, "more_body": True})
        async for chunk in iterator:
            output_bytes += len(chunk)
            if trace.get("first_byte_ms") is None:
                trace["first_byte_ms"] = (time.monotonic() - started) * 1000
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    except AudioShimError as exc:
        trace["error"] = "audio_transcode_stream_failed"
        trace["audio_error"] = str(exc)
        return int(upstream.status_code), output_bytes
    finally:
        await iterator.aclose()
        await upstream.aclose()
    trace["transport_complete"] = True
    trace["structural_complete"] = True
    return int(upstream.status_code), output_bytes


__all__ = [
    "LiveAudioRequest",
    "is_live_audio_request",
    "multipart_model",
    "prepare_live_request",
    "response_plan",
    "stream_response",
]
