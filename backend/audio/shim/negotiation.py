"""Codec negotiation for audio requests and responses.

The planner answers one question everywhere: does the engine already speak the
codec the client asked for? If yes, the request stays byte-faithful. If no, the
shim decodes/encodes at the edge. Decisions use observed transport facts (the
upstream content type) first and the engine's declared capabilities second, so
an engine that natively supports a codec is never re-encoded and an engine that
does not is never asked to produce it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from backend.audio.shim.capabilities import (
    AudioCodecSupport,
    preferred_input_codec,
    support_for_engine,
)
from backend.audio.shim.codecs import (
    codec_for_content_type,
    get_codec,
    media_type_for,
    normalize_codec,
)
from backend.audio.shim.errors import AudioCodecError

PASSTHROUGH_FORMATS = frozenset({"", "json", "b64_json", "sse"})

ACTION_NONE = "none"
ACTION_ENCODE = "encode"
ACTION_DECODE = "decode"


@dataclass(frozen=True)
class AudioTranscodePlan:
    """One request's source/target codec decision."""

    action: str = ACTION_NONE
    source_codec: Optional[str] = None
    target_codec: Optional[str] = None
    media_type: str = ""
    reason: str = ""
    engine: str = ""
    # True when the engine response is SSE speech events carrying base64 PCM
    # rather than a self-describing audio body.
    sse: bool = False
    input_sample_rate: Optional[int] = None
    input_channels: Optional[int] = None

    @property
    def transcodes(self) -> bool:
        return self.action != ACTION_NONE


def _query_value(query: Any, key: str) -> str:
    if query is None:
        return ""
    if isinstance(query, Mapping):
        value = query.get(key)
        if isinstance(value, (list, tuple)):
            value = value[0] if value else ""
        return str(value or "").strip()
    text = str(query)
    for pair in text.split("&"):
        name, _separator, value = pair.partition("=")
        if name == key:
            return value.strip()
    return ""


def requested_output_codec(
    *,
    body: Optional[Mapping[str, Any]] = None,
    query: Any = None,
    accept: Any = None,
) -> Optional[str]:
    """Resolve the client's requested output codec, or ``None`` for native.

    Precedence: explicit JSON response/output field, explicit query parameter,
    then the ``Accept`` header. Invalid explicit values raise
    :class:`AudioCodecError` instead of silently falling back.
    """
    explicit: Any = None
    if isinstance(body, Mapping):
        for key in ("response_format", "output_format", "audio_format", "format"):
            if body.get(key) not in (None, ""):
                explicit = body.get(key)
                break
    if explicit is None:
        for key in ("response_format", "output_format", "audio_format", "format"):
            value = _query_value(query, key)
            if value:
                explicit = value
                break
    if explicit is not None:
        text = str(explicit).strip().lower()
        if text in PASSTHROUGH_FORMATS:
            return None
        codec = normalize_codec(text)
        if codec is None:
            supported = ", ".join(codec.id for codec in _all_codecs())
            raise AudioCodecError(
                f"Unsupported audio response format '{explicit}'. Use one of: {supported}."
            )
        return codec
    from backend.audio.shim.codecs import accept_codec

    return accept_codec(accept)


def _all_codecs():
    from backend.audio.shim.codecs import CODECS

    return CODECS.values()


def plan_output(
    *,
    engine_id: Optional[str],
    requested: Optional[str] = None,
    upstream_content_type: Any = None,
    status_code: int = 200,
    allow_transcode: bool = True,
) -> AudioTranscodePlan:
    """Plan the response path from what the engine actually produced."""
    support = support_for_engine(engine_id)
    source = codec_for_content_type(upstream_content_type)
    target = normalize_codec(requested) if requested else None
    if requested and target is None:
        raise AudioCodecError(f"Unsupported audio response format '{requested}'.")
    if status_code >= 400 or target is None or requested in PASSTHROUGH_FORMATS:
        return AudioTranscodePlan(
            action=ACTION_NONE,
            source_codec=source,
            target_codec=target,
            media_type=str(upstream_content_type or ""),
            reason="client did not request a compressed codec",
            engine=support.engine,
        )
    if source == target:
        return AudioTranscodePlan(
            action=ACTION_NONE,
            source_codec=source,
            target_codec=target,
            media_type=media_type_for(target),
            reason=f"engine already produced {target}",
            engine=support.engine,
        )
    if source is None:
        content_type = str(upstream_content_type or "").split(";", 1)[0].strip().lower()
        if not (content_type.startswith("audio/") or content_type == "application/octet-stream"):
            return AudioTranscodePlan(
                action=ACTION_NONE,
                target_codec=target,
                media_type=str(upstream_content_type or ""),
                reason="engine response is not audio",
                engine=support.engine,
            )
    if not allow_transcode:
        return AudioTranscodePlan(
            action=ACTION_NONE,
            source_codec=source,
            target_codec=target,
            media_type=str(upstream_content_type or ""),
            reason="transcoding disabled",
            engine=support.engine,
        )
    return AudioTranscodePlan(
        action=ACTION_ENCODE,
        source_codec=source,
        target_codec=target,
        media_type=media_type_for(target),
        reason=(
            f"engine produced {source or 'unknown audio'}, client requested {target}"
            if source
            else f"engine audio type unknown, client requested {target}"
        ),
        engine=support.engine,
    )


def plan_input(
    *,
    engine_id: Optional[str],
    source_codec: Optional[str],
    live: bool = False,
    force_wav: bool = False,
) -> AudioTranscodePlan:
    """Plan how a client upload/stream reaches an engine.

    ``force_wav`` preserves Studio's historical transcription behavior for
    callers that know the engine contract requires WAV. Otherwise a codec the
    engine declares is forwarded untouched.
    """
    support = support_for_engine(engine_id)
    source = normalize_codec(source_codec) if source_codec else None
    if source is None and not force_wav:
        return AudioTranscodePlan(
            action=ACTION_NONE,
            reason="audio codec is unknown; forwarded unchanged",
            engine=support.engine,
        )
    supported = support.streaming_input if live else (support.input - {"pcm"})
    if source in supported and not force_wav:
        return AudioTranscodePlan(
            action=ACTION_NONE,
            source_codec=source,
            media_type=media_type_for(source),
            reason=f"engine accepts {source} natively",
            engine=support.engine,
        )
    target = preferred_input_codec(support, streaming=live)
    deliverable = support.streaming_input if live else support.input
    if target not in deliverable:
        raise AudioCodecError(
            f"Engine '{support.engine or 'audio'}' declares no usable input codec "
            f"for {source or 'unknown audio'}; decoded audio cannot be delivered.",
            status_code=501,
        )
    return AudioTranscodePlan(
        action=ACTION_DECODE,
        source_codec=source,
        target_codec=target,
        media_type=media_type_for(target),
        reason=(
            f"engine does not accept {source}; decoding to {target}"
            if source
            else f"audio codec is unknown; decoding to {target}"
        ),
        engine=support.engine,
    )


def engine_support(engine_id: Optional[str]) -> AudioCodecSupport:
    return support_for_engine(engine_id)


def plan_transcodes_output(plan: AudioTranscodePlan) -> bool:
    return plan.action == ACTION_ENCODE and get_codec(plan.target_codec or "") is not None
