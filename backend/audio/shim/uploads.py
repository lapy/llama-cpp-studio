"""Upload-side codec decisions and conversion.

Multipart/file uploads are buffered one file at a time by the HTTP layer, so the
shim's job here is negotiation plus one bounded ffmpeg conversion. The same
``plan_input`` decision used by live streams selects passthrough for a codec the
engine declares and WAV conversion otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.audio.shim.codecs import is_wav_content, media_type_for, sniff_codec
from backend.audio.shim.errors import AudioCodecError
from backend.audio.shim.negotiation import AudioTranscodePlan, plan_input


@dataclass(frozen=True)
class PreparedUpload:
    """A file part ready to forward, plus the decision that shaped it."""

    content: bytes
    filename: str
    content_type: str
    plan: AudioTranscodePlan

    @property
    def transcoded(self) -> bool:
        return self.plan.transcodes


def prepare_upload(
    content: bytes,
    *,
    engine_id: Optional[str] = None,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    force_wav: bool = False,
) -> PreparedUpload:
    """Return bytes the engine can consume, converting only when necessary.

    Raises :class:`~backend.audio.format_convert.AudioConvertError` for an
    unreadable media payload and :class:`AudioCodecError` when the engine
    declares no usable upload codec.
    """
    if not content:
        raise AudioCodecError("Empty audio upload")
    source = sniff_codec(content, content_type=content_type, filename=filename)
    # An unrecognized non-WAV payload is still decoded when possible: the
    # converter's error is more actionable than an engine 400 about a codec it
    # never saw. WAV itself stays byte-faithful.
    unknown_media = source is None and not is_wav_content(content)
    plan = plan_input(
        engine_id=engine_id,
        source_codec=source,
        live=False,
        force_wav=force_wav or unknown_media,
    )
    if not plan.transcodes:
        name = str(filename or "").strip() or "audio"
        return PreparedUpload(
            content=content,
            filename=name,
            content_type=str(content_type or media_type_for(source) or "application/octet-stream"),
            plan=plan,
        )
    if plan.target_codec != "wav":
        raise AudioCodecError(
            f"Upload conversion target {plan.target_codec!r} is not a container; "
            "the shim can only deliver WAV uploads.",
            status_code=501,
        )
    # Imported lazily: the legacy converter owns ffprobe/layout handling and
    # imports FastAPI, which the codec/streaming core deliberately avoids.
    from backend.audio.format_convert import ensure_wav_bytes

    wav, wav_name = ensure_wav_bytes(
        content,
        filename=filename,
        content_type=content_type,
        sample_rate=sample_rate,
        channels=channels,
    )
    return PreparedUpload(
        content=wav,
        filename=wav_name,
        content_type="audio/wav",
        plan=plan,
    )


def accepts_native_upload(
    content: bytes,
    *,
    engine_id: Optional[str] = None,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> bool:
    """Cheap check used by callers that only need the passthrough decision."""
    source = sniff_codec(content, content_type=content_type, filename=filename)
    if source is None:
        return False
    if is_wav_content(content):
        return True
    return not plan_input(engine_id=engine_id, source_codec=source, live=False).transcodes
