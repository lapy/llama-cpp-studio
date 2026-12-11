"""Canonical audio codecs, container sniffing, and ffmpeg argv.

The shim speaks one vocabulary for every engine and client. A codec is the
combination a caller asks for (``opus``, ``mp3``, ``wav``, ``pcm``, ...), not a
particular ffmpeg encoder name: containers, MIME types, file extensions, and the
streaming-safe ffmpeg options for each codec live here so no transport branch
has to hardcode them.

The registry is deliberately data-only. Adding a codec is one entry; the
negotiation and streaming layers consume the same facts.
"""

from __future__ import annotations

import re
import struct
import wave
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Iterable, Mapping, Optional

_PCM_FAMILY = "pcm"
_COMPRESSED_FAMILY = "compressed"

# Conservative upper bounds shared by the codec/stream layers.
MAX_SAMPLE_RATE = 384_000
MAX_CHANNELS = 8
DEFAULT_PCM_SAMPLE_RATE = 16_000
DEFAULT_PCM_CHANNELS = 1

_BITRATE_RE = re.compile(r"^\d+(?:\.\d+)?(?:[kKmM])?$")


@dataclass(frozen=True)
class AudioCodec:
    """One client-facing codec/container pair and its ffmpeg representation."""

    id: str
    mime_type: str
    container: str
    encoder: Optional[str]
    ffmpeg_muxer: str
    family: str
    extensions: tuple[str, ...] = ()
    # A streaming codec can be emitted incrementally without seeking back over
    # the output. WAV is streaming-capable as a passthrough, but a transcoded
    # WAV needs header patching and is therefore not used as a low-latency
    # output target unless the caller explicitly asks for it.
    streaming: bool = True
    # Base encoder options. Codec-specific low-latency defaults belong here;
    # callers may override bitrate/application/sample layout.
    encoder_args: tuple[str, ...] = ()
    aliases: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""


_CODECS: tuple[AudioCodec, ...] = (
    AudioCodec(
        id="wav",
        mime_type="audio/wav",
        container="wav",
        encoder="pcm_s16le",
        ffmpeg_muxer="wav",
        family=_PCM_FAMILY,
        extensions=(".wav", ".wave"),
        streaming=True,
        description="RIFF/WAVE signed 16-bit PCM",
    ),
    AudioCodec(
        id="pcm",
        mime_type="audio/pcm",
        container="raw",
        encoder="pcm_s16le",
        ffmpeg_muxer="s16le",
        family=_PCM_FAMILY,
        extensions=(".pcm", ".s16le", ".raw"),
        streaming=True,
        description="Raw signed 16-bit little-endian PCM",
    ),
    AudioCodec(
        id="mp3",
        mime_type="audio/mpeg",
        container="mp3",
        encoder="libmp3lame",
        ffmpeg_muxer="mp3",
        family=_COMPRESSED_FAMILY,
        extensions=(".mp3",),
        # The Xing/Info frame is written at the end unless disabled; a live MP3
        # stream must not wait for the encoder to finish before it can play.
        encoder_args=(
            "-b:a",
            "128k",
            "-write_xing",
            "0",
            "-id3v2_version",
            "0",
        ),
        aliases=("mpeg", "mp3lame"),
        description="MPEG-1/2 Audio Layer III",
    ),
    AudioCodec(
        id="opus",
        mime_type="audio/opus",
        container="ogg",
        encoder="libopus",
        ffmpeg_muxer="opus",
        family=_COMPRESSED_FAMILY,
        extensions=(".opus",),
        encoder_args=(
            "-b:a",
            "64k",
            "-application",
            "lowdelay",
            "-frame_duration",
            "10",
            "-vbr",
            "off",
            "-compression_level",
            "5",
        ),
        aliases=("libopus", "opus_ogg", "ogg_opus"),
        description="Opus in Ogg (low-delay profile)",
    ),
    AudioCodec(
        id="ogg",
        mime_type="audio/ogg",
        container="ogg",
        encoder="libopus",
        ffmpeg_muxer="ogg",
        family=_COMPRESSED_FAMILY,
        extensions=(".ogg", ".oga"),
        encoder_args=(
            "-b:a",
            "64k",
            "-application",
            "lowdelay",
            "-frame_duration",
            "10",
            "-vbr",
            "off",
        ),
        aliases=("ogg_vorbis",),
        description="Ogg container (Opus by default; Vorbis can be decoded)",
    ),
    AudioCodec(
        id="webm",
        mime_type="audio/webm",
        container="webm",
        encoder="libopus",
        ffmpeg_muxer="webm",
        family=_COMPRESSED_FAMILY,
        extensions=(".webm",),
        encoder_args=(
            "-b:a",
            "64k",
            "-application",
            "lowdelay",
            "-frame_duration",
            "10",
            "-vbr",
            "off",
            "-live",
            "1",
        ),
        aliases=("webm_opus",),
        description="WebM/Opus, browser MediaSource friendly",
    ),
    AudioCodec(
        id="aac",
        mime_type="audio/aac",
        container="adts",
        encoder="aac",
        ffmpeg_muxer="adts",
        family=_COMPRESSED_FAMILY,
        extensions=(".aac", ".adts", ".m4a", ".mp4"),
        encoder_args=("-b:a", "128k"),
        aliases=("m4a", "adts"),
        description="AAC in ADTS",
    ),
    AudioCodec(
        id="flac",
        mime_type="audio/flac",
        container="flac",
        encoder="flac",
        ffmpeg_muxer="flac",
        family=_COMPRESSED_FAMILY,
        extensions=(".flac",),
        encoder_args=("-compression_level", "5"),
        description="Free Lossless Audio Codec",
    ),
    AudioCodec(
        id="vorbis",
        mime_type="audio/vorbis",
        container="ogg",
        encoder="libvorbis",
        ffmpeg_muxer="ogg",
        family=_COMPRESSED_FAMILY,
        extensions=(".vorbis",),
        encoder_args=("-q:a", "4"),
        description="Vorbis in Ogg",
    ),
)

CODECS: Mapping[str, AudioCodec] = {codec.id: codec for codec in _CODECS}

_ALIASES: dict[str, str] = {}
for _codec in _CODECS:
    _ALIASES[_codec.id] = _codec.id
    for _alias in _codec.aliases:
        _ALIASES[_alias] = _codec.id
    for _extension in _codec.extensions:
        _ALIASES[_extension.lstrip(".")] = _codec.id

_MIME_ALIASES: Mapping[str, str] = {
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
    "audio/vnd.wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/x-mp3": "mp3",
    "audio/opus": "opus",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/webm": "webm",
    "audio/x-webm": "webm",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/adts": "aac",
    "audio/mp4": "aac",
    "audio/x-m4a": "aac",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/vorbis": "vorbis",
    "audio/pcm": "pcm",
    "audio/l16": "pcm",
    "audio/raw": "pcm",
}

# Formats an engine may natively speak without any transcoding.
NATIVE_PCM_CODECS = frozenset({"wav", "pcm"})


def get_codec(name: str) -> Optional[AudioCodec]:
    """Return the canonical codec for a name, MIME type, or extension."""
    return CODECS.get(normalize_codec(name) or "")


def normalize_codec(value: Any) -> Optional[str]:
    """Normalize a user/engine codec label to a canonical id.

    Accepts names, MIME types, file extensions, and common synonyms. Returns
    ``None`` for empty or unknown values rather than guessing.
    """
    text = str(value or "").strip().lower()
    if not text:
        return None
    if ";" in text:
        text = text.split(";", 1)[0].strip()
    if text in _MIME_ALIASES:
        return _MIME_ALIASES[text]
    if text.startswith("audio/") or text.startswith("application/"):
        return None
    text = text.lstrip(".")
    return _ALIASES.get(text)


def codec_for_content_type(content_type: Any) -> Optional[str]:
    """Canonical codec for an HTTP content type, ignoring parameters."""
    text = str(content_type or "").strip().lower()
    if not text:
        return None
    media = text.split(";", 1)[0].strip()
    codec = _MIME_ALIASES.get(media)
    if codec:
        # ``audio/ogg; codecs=opus`` is explicitly Opus, not a generic Ogg.
        parameters = text.partition(";")[2]
        if codec == "ogg" and "opus" in parameters:
            return "opus"
        return codec
    return None


def codec_for_filename(filename: Any) -> Optional[str]:
    text = str(filename or "").strip().lower()
    if "." not in text:
        return None
    return _ALIASES.get(text.rsplit(".", 1)[-1])


def media_type_for(codec: Any) -> str:
    entry = get_codec(str(codec or ""))
    return entry.mime_type if entry else "application/octet-stream"


def is_audio_content_type(content_type: Any) -> bool:
    media = str(content_type or "").split(";", 1)[0].strip().lower()
    return media.startswith("audio/") or media in ("application/ogg", "application/octet-stream")


def is_streaming_codec(name: Any) -> bool:
    entry = get_codec(str(name or ""))
    return bool(entry and entry.streaming)


def is_pcm_codec(name: Any) -> bool:
    entry = get_codec(str(name or ""))
    return bool(entry and entry.family == _PCM_FAMILY)


def is_wav_content(content: bytes) -> bool:
    return len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WAVE"


def wav_data_chunk_readable(content: bytes) -> bool:
    """Return True when the WAV ``data`` chunk size matches available bytes.

    ffmpeg's ``pipe:1`` WAV muxer often writes ``0xFFFFFFFF`` size fields because
    it cannot seek the stream to patch the header. Engines that validate the
    data chunk then reject the payload, so upload conversion rebuilds the
    header itself.
    """
    if not is_wav_content(content):
        return False
    offset = 12
    length = len(content)
    while offset + 8 <= length:
        chunk_id = content[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", content, offset + 4)[0]
        data_start = offset + 8
        data_end = data_start + chunk_size
        if chunk_id == b"data":
            return data_end <= length
        offset = data_end + (chunk_size % 2)
    return False


def wav_layout(content: bytes) -> Optional[tuple[int, int]]:
    """Return ``(sample_rate, channels)`` from a WAV header when readable."""
    if not is_wav_content(content) or len(content) < 24:
        return None
    try:
        with wave.open(BytesIO(content), "rb") as handle:
            return handle.getframerate(), handle.getnchannels()
    except (wave.Error, EOFError):
        return None


def pcm16le_to_wav(pcm: bytes, *, channels: int, sample_rate: int) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buf.getvalue()


def finalize_wav_bytes(content: bytes) -> bytes:
    """Patch pipe-style WAV size fields to their real values.

    ffmpeg's WAV muxer writes ``0xFFFFFFFF`` for the RIFF and data sizes when
    the output is not seekable. Some clients (including audio engines) reject
    that. WAV is buffered by the shim before delivery, so the real sizes are
    known and can be written back.
    """
    if not is_wav_content(content):
        return content
    data = bytearray(content)
    struct.pack_into("<I", data, 4, max(0, len(data) - 8))
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        if chunk_id == b"data":
            struct.pack_into("<I", data, offset + 4, max(0, len(data) - offset - 8))
            break
        if chunk_size == 0xFFFFFFFF:
            break
        offset += 8 + chunk_size + (chunk_size % 2)
    return bytes(data)


def sniff_codec(
    content: bytes,
    *,
    content_type: Any = None,
    filename: Any = None,
) -> Optional[str]:
    """Identify a codec from leading bytes, then content type, then filename.

    Magic wins because a misleading upload/content type is common. Raw PCM has
    no magic and is only recognized from metadata.
    """
    if content:
        if is_wav_content(content):
            return "wav"
        if content[:4] == b"OggS":
            head = content[:256]
            if b"OpusHead" in head:
                return "opus"
            if b"\x01vorbis" in head:
                return "vorbis"
            return "ogg"
        if content[:4] == b"fLaC":
            return "flac"
        if content[:4] == b"\x1aE\xdf\xa3":
            return "webm"
        if content[:3] == b"ID3":
            return "mp3"
        if len(content) >= 2 and content[0] == 0xFF and (content[1] & 0xE0) == 0xE0:
            # ADTS and MPEG audio share the 11-bit sync word. Metadata decides;
            # without it MPEG audio is the more common upload.
            hinted = codec_for_content_type(content_type) or codec_for_filename(filename)
            if hinted == "aac":
                return "aac"
            return "mp3"
        if len(content) >= 12 and content[4:8] == b"ftyp":
            return "aac"
        if content[:5] in (b"#!AMR", b"#!AMR\n"):
            return None
    return codec_for_content_type(content_type) or codec_for_filename(filename)


def valid_layout(sample_rate: Any, channels: Any) -> Optional[tuple[int, int]]:
    try:
        rate = int(sample_rate)
        count = int(channels)
    except (TypeError, ValueError):
        return None
    if rate <= 0 or rate > MAX_SAMPLE_RATE or count <= 0 or count > MAX_CHANNELS:
        return None
    return rate, count


def normalize_bitrate(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    if not _BITRATE_RE.match(text):
        raise ValueError(f"invalid audio bitrate {value!r}")
    return text


def normalize_application(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text not in {"voip", "audio", "lowdelay"}:
        raise ValueError("audio application must be voip, audio, or lowdelay")
    return text


def encoder_args(
    codec: Any,
    *,
    bitrate: Any = None,
    sample_rate: Any = None,
    channels: Any = None,
    application: Any = None,
) -> list[str]:
    """ffmpeg output options for *codec* with optional caller overrides."""
    entry = get_codec(str(codec or ""))
    if entry is None:
        raise ValueError(f"unsupported audio codec {codec!r}")
    options: list[str] = []
    if entry.encoder:
        options.extend(["-c:a", entry.encoder])
    options.extend(entry.encoder_args)
    layout = valid_layout(sample_rate, channels) if sample_rate or channels else None
    if layout:
        rate, count = layout
        options.extend(["-ar", str(rate), "-ac", str(count)])
    rate_override = normalize_bitrate(bitrate) if bitrate is not None else None
    if rate_override:
        options.extend(["-b:a", rate_override])
    app_override = normalize_application(application) if application is not None else None
    if app_override and entry.encoder == "libopus":
        options.extend(["-application", app_override])
    return options


def output_args(
    codec: Any,
    *,
    bitrate: Any = None,
    sample_rate: Any = None,
    channels: Any = None,
    application: Any = None,
) -> list[str]:
    """Complete ffmpeg output tail (codec options + muxer)."""
    entry = get_codec(str(codec or ""))
    if entry is None:
        raise ValueError(f"unsupported audio codec {codec!r}")
    args = encoder_args(
        entry.id,
        bitrate=bitrate,
        sample_rate=sample_rate,
        channels=channels,
        application=application,
    )
    # Low-delay Ogg pages: the default one-second page duration adds a full
    # second of multiplexing latency to an otherwise 10 ms Opus frame.
    if entry.ffmpeg_muxer in ("ogg", "opus"):
        args.extend(["-page_duration", "10000"])
    # Each packet is flushed downstream instead of waiting for the muxer's
    # internal write buffer; this is what makes the first TTS chunk audible
    # before generation finishes.
    args.extend(["-flush_packets", "1", "-f", entry.ffmpeg_muxer])
    return args


def decode_args(
    *,
    codec: Any = None,
    sample_rate: Any = None,
    channels: Any = None,
    sample_format: str = "s16le",
) -> list[str]:
    """ffmpeg input options for a known raw layout or container.

    Compressed containers self-describe and need no input options. Raw PCM does
    not, so the shim always announces its layout to ffmpeg.
    """
    entry = get_codec(str(codec or "")) if codec else None
    if entry is None:
        return []
    if entry.family != _PCM_FAMILY:
        return []
    options: list[str] = ["-f", str(sample_format or "s16le")]
    layout = valid_layout(sample_rate, channels)
    rate, count = layout or (DEFAULT_PCM_SAMPLE_RATE, DEFAULT_PCM_CHANNELS)
    options.extend(["-ar", str(rate), "-ac", str(count)])
    return options


def accept_codec(accept_header: Any) -> Optional[str]:
    """Pick a supported codec from an ``Accept`` header.

    Explicit audio media types win over ``audio/*``, which maps to WAV because
    every audio engine in Studio can produce it. Quality zero entries are
    ignored.
    """
    text = str(accept_header or "").strip()
    if not text:
        return None
    candidates: list[tuple[float, int, str]] = []
    wildcard = False
    for index, part in enumerate(text.split(",")):
        media, _, parameters = part.partition(";")
        media = media.strip().lower()
        quality = 1.0
        for parameter in parameters.split(";"):
            key, _, value = parameter.partition("=")
            if key.strip().lower() == "q":
                try:
                    quality = float(value.strip())
                except ValueError:
                    quality = 0.0
        if quality <= 0 or not media:
            continue
        if media == "audio/*":
            wildcard = True
            continue
        codec = _MIME_ALIASES.get(media) or normalize_codec(media)
        if codec == "ogg" and "opus" in parameters.lower():
            codec = "opus"
        if codec:
            candidates.append((quality, index, codec))
    if candidates:
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return candidates[0][2]
    return "wav" if wildcard else None


def describe_codecs() -> list[dict[str, Any]]:
    """JSON-friendly registry rows for capability/status surfaces."""
    rows = []
    for codec in _CODECS:
        rows.append(
            {
                "id": codec.id,
                "mime_type": codec.mime_type,
                "container": codec.container,
                "family": codec.family,
                "extensions": list(codec.extensions),
                "streaming": codec.streaming,
                "description": codec.description,
                "aliases": list(codec.aliases),
            }
        )
    return rows


def codec_ids() -> tuple[str, ...]:
    return tuple(codec.id for codec in _CODECS)


def unknown_codec_error(value: Any) -> str:
    supported = ", ".join(codec_ids())
    return f"Unsupported audio codec '{value}'. Use one of: {supported}."


def normalize_codec_or_error(value: Any) -> Optional[str]:
    """Normalize a non-empty codec label, raising ``ValueError`` when unknown."""
    text = str(value or "").strip()
    if not text:
        return None
    codec = normalize_codec(text)
    if codec is None:
        raise ValueError(unknown_codec_error(value))
    return codec


def coerce_codec_list(values: Iterable[Any]) -> tuple[str, ...]:
    """Normalize a declared capability list, dropping unknown labels."""
    output: list[str] = []
    for value in values:
        codec = normalize_codec(value)
        if codec and codec not in output:
            output.append(codec)
    return tuple(output)
